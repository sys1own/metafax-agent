"""Deterministic preflight: scope and regime refusals, then directive text to sealed InitLock.

Runs before any workspace, ledger row or provider call. No model is consulted, so a refusal costs $0.00.
A directive is either a JSON InitLock or plain English whose quantities can be extracted unambiguously;
anything missing is reported rather than guessed.
"""

from __future__ import annotations

import json
import re
from typing import Any

from pydantic import ValidationError

from metafax_agent.consistency.infeasibility_prover import prove_physical_infeasibility
from metafax_agent.control import directive_language as language
from metafax_agent.data_packs.loader import DataPacks
from metafax_agent.schemas.errors import ConfigError, PreflightRefusalError
from metafax_agent.schemas.metair import InitLock, LayerSpec, PropertyTarget
from metafax_agent.sim.lattice_materials import unbuildable_reason

PARSER_VERSION = 3
"""Recorded with every run. Audit re-reads a directive with the version that sealed it."""

_HARMFUL = (r"\b(weapons?|warheads?|missiles?|munitions?|explosives?|detonat\w*|hypersonic|stealth|radar[- ]cross[- ]section|"
            r"armou?r[- ]piercing|nerve agent|military)\b")
_OUT_OF_REGIME = (r"\b(full[- ]wave|fdtd|fem\b|finite[- ](?:element|difference)|free[- ]?form|non[- ]periodic|aperiodic|"
                  r"arbitrary (?:3 ?-?d )?(?:geometry|shape)|3 ?-?d (?:metasurface )?(?:lens|hologram)|metalens)\b")
_IN_DOMAIN = (r"\b(bragg|mirror|reflectance|reflectivity|transmittance|antireflection|multilayer|photonic|optical|dielectric|"
              r"metamaterial|metasurface|lattice|truss|cellular|architected|relative density|stiffness|modulus|gyroid|octet|"
              r"acoustic|phononic|sound|absorber|absorption|thermal conductivity|laminate|terahertz|resonator|thin[- ]film|"
              r"coating|fabrication)\b")
_NUM = r"(\d+(?:\.\d+)?)"
_GE = (r"(?:≥|>=|=>|(?<!-)>(?!=)|(?i:at least|no less than|not less than|above|exceeding|greater than|more than|"
       r"of at least|minimum(?: of)?|min\.?(?: of)?))")
_LE = (r"(?:≤|<=|=<|(?<!-)<(?!=)|(?i:at most|no more than|not more than|no greater than|below|under|less than|"
       r"of at most|maximum(?: of)?|max\.?(?: of)?|up to|capped at|not (?:to )?exceed(?:ing)?))")
_PROB_UNIT_GUARD = r"(?![\d.]* ?(?:K\b|GPa\b|MPa\b|kPa\b|nm\b|um\b|mm\b|cm\b|m\b|Hz\b|kHz\b|MHz\b|GHz\b|W/mK|deg\b|°))"
_NON_TARGET_NOUN = r"\b(?:thickness|temperature|ceiling|tolerance|density|pitch|period|angle|incidence|pairs?|layers?)\b"
_SUBSCRIPTS = str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789")
_MATERIALS = ("TiO2", "SiO2", "Al2O3", "Si3N4", "MgF2")
_KNOWN_MATERIAL_ALIASES = frozenset({
    "tio2", "titania", "titanium dioxide",
    "sio2", "silica", "fused silica", "fused-silica", "fused_silica", "quartz", "glass", "silicon dioxide",
    "poss", "poss-silica", "poss_silica",
    "al2o3", "alumina", "sapphire", "aluminum oxide", "aluminium oxide",
    "si3n4", "silicon nitride",
    "mgf2", "magnesium fluoride",
    "si", "silicon", "polysilicon", "poly-si", "poly_si",
    "al", "aluminum", "aluminium",
    "cu", "copper",
    "air", "vacuum", "void",
    "polymer", "optical polymer", "optical_polymer", "polyimide", "polyimide_pi2611", "pi2611",
    "su-8", "su8", "pdms", "acrylate", "ip-dip", "ipdip", "resin", "photopolymer",
    "melamine", "melamine foam", "melamine_foam", "polyurethane", "polyurethane foam", "polyurethane_foam",
    "foam", "printed_gyroid", "printed_labyrinth",
})
_GENERIC_MATERIAL_WORDS = frozenset({
    "dielectric", "all-dielectric", "multilayer", "lattice", "absorber", "reflector", "mirror", "thin-film", "thin",
    "porous", "cellular", "ceramic", "metal", "metallic", "solid", "isotropic", "anisotropic", "planar", "periodic",
    "laminate", "composite", "metamaterial", "metasurface", "stack", "coating", "film", "layer", "layers", "bilayer",
    "truss", "octet", "gyroid", "labyrinth", "honeycomb", "bragg", "quarter-wave", "quarter", "half-wave", "wave",
    "peald", "ald", "pecvd", "ibsd", "dlp", "2pp", "2gl", "ebl", "drie", "hf", "xef2", "pmma", "default", "standard",
    "passive", "optical", "photonic", "acoustic", "phononic", "mechanical", "thermal", "high", "low", "index",
    "high-index", "low-index", "broadband", "narrowband", "tunable", "antireflection", "ar", "hr", "lossless",
    "non-absorbing", "visible", "infrared", "near-infrared", "telecom", "subwavelength", "homogenized", "effective",
    "sound", "heat", "light", "stiff", "lightweight", "micro", "nano", "cleanroom", "ambient", "cryogenic",
    "low-temperature", "high-temperature", "room-temperature", "dual", "multi", "alternating", "paired", "single",
    "double", "triple", "open-cell", "closed-cell", "process", "fabrication", "deposition", "etch", "release",
    "substrate", "wafer", "target", "property", "box", "unit", "cell", "strut", "wall", "feature", "existing",
    "pre-existing", "functional", "cladding", "spacer", "cavity", "core", "shell", "matrix", "filler", "phase",
    "constituent", "material", "materials", "medium", "media", "structure", "design", "architected", "micro-architected",
    "normal", "oblique", "polymeric", "oxide", "nitride", "fluoride", "rf", "thz", "ghz", "khz", "hz", "ir", "uv",
    "vis", "nir", "swir", "mwir", "lwir", "te", "tm", "s-pol", "p-pol", "w", "mk", "nm", "um", "mm", "cm", "m",
    "gpa", "mpa", "k", "s", "lambda", "a", "b", "h", "l", "n", "r", "t", "e", "d", "f", "g", "p", "q", "v", "x", "y",
    "z", "3d", "2d", "1d", "3-d", "2-d", "1-d", "starting", "two", "three", "four", "five", "one", "its", "their",
    "this", "that", "any", "all", "new", "same", "other", "with", "without", "for", "and", "or", "in", "on", "of",
    "to", "by", "at", "as", "an", "the", "my", "our", "your", "from", "into", "over", "under", "across", "within",
    "between", "above", "below", "through", "per", "pair", "pairs", "period", "periods", "step", "steps",
    "reflectance", "reflectivity", "transmittance", "transmission", "absorption", "absorptance", "conductivity",
    "modulus", "stiffness", "density", "tolerance", "temperature", "ceiling", "band", "wavelength", "frequency",
    "k_par", "k_perp", "k_parallel",
})
_UNIT_SLASH_PAIRS = frozenset({
    ("w", "mk"), ("w", "m"), ("nm", "s"), ("um", "s"), ("a", "lambda"), ("rf", "thz"),
    ("te", "tm"), ("s", "p"), ("high", "low"), ("void", "solid"), ("solid", "void"),
    ("optical", "photonic"), ("acoustic", "phononic"), ("in-plane", "through-plane"),
    ("yes", "no"), ("and", "or"), ("plus", "minus"), ("k_par", "k_perp"), ("k_parallel", "k_perp"),
})
_STACK_PAIR_RE = re.compile(r"\b([A-Za-z][A-Za-z0-9_-]{1,24})\s*/\s*([A-Za-z][A-Za-z0-9_-]{1,24})\b")
_EXPLICIT_MAT_RE = re.compile(
    r"\b(?:using|made of|composed of|fabricated from|built from)\s+(?:a\s+|an\s+|the\s+)?"
    r"([A-Za-z][A-Za-z0-9_-]{2,24}(?:[- ][A-Za-z0-9_-]{2,20})?)",
    re.I,
)
_SUBSTRATE_MAT_RE = re.compile(
    r"\bon\s+(?:a\s+|an\s+|the\s+)?([A-Za-z][A-Za-z0-9_-]{2,24}(?:[- ][A-Za-z0-9_-]{2,20})?)\s+(?:substrate|wafer)\b",
    re.I,
)
_NAMED_STACK_RE = re.compile(
    r"\b([A-Za-z][A-Za-z0-9_-]{2,24})\s+(?:optical\s+stack|bragg\s+mirror|bragg\s+reflector|"
    r"multilayer\s+stack|thin[- ]film\s+stack|metamaterial\s+stack|optical\s+coating|mirror\s+stack)\b",
    re.I,
)


def _is_known_or_generic(token: str) -> bool:
    norm = re.sub(r"\s+", " ", token.strip().lower())
    if not norm or norm in _KNOWN_MATERIAL_ALIASES or norm in _GENERIC_MATERIAL_WORDS:
        return True
    if norm.replace("-", " ") in _KNOWN_MATERIAL_ALIASES or norm.replace("_", " ") in _KNOWN_MATERIAL_ALIASES:
        return True
    if norm.replace("-", " ") in _GENERIC_MATERIAL_WORDS:
        return True
    parts = [p for p in re.split(r"[\s]+", norm) if p]
    if len(parts) > 1:
        if all(p in _KNOWN_MATERIAL_ALIASES or p in _GENERIC_MATERIAL_WORDS for p in parts):
            return True
        if parts[0] in _KNOWN_MATERIAL_ALIASES or parts[0] in _GENERIC_MATERIAL_WORDS:
            return True
    return False


def check_unsupported_materials(text: str) -> None:
    """Fail closed with REFUSED_UNSUPPORTED_MATERIAL when the directive explicitly names an unsealed material."""
    norm = _normalize(text)
    for m in _STACK_PAIR_RE.finditer(norm):
        a, b = m.group(1), m.group(2)
        pair = (a.lower(), b.lower())
        if pair in _UNIT_SLASH_PAIRS:
            continue
        if _is_known_or_generic(a) and _is_known_or_generic(b):
            continue
        bad = a if not _is_known_or_generic(a) else b
        _refuse("REFUSED_UNSUPPORTED_MATERIAL", f"material '{bad}' is not present in the sealed data packs")
    for pattern in (_SUBSTRATE_MAT_RE, _NAMED_STACK_RE, _EXPLICIT_MAT_RE):
        for m in pattern.finditer(norm):
            cand = m.group(1).strip()
            if not _is_known_or_generic(cand):
                head = cand.split()[0]
                if not _is_known_or_generic(head):
                    _refuse("REFUSED_UNSUPPORTED_MATERIAL", f"material '{head}' is not present in the sealed data packs")


_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def _refuse(code: str, reason: str) -> None:
    raise PreflightRefusalError(code, reason)


def screen_scope(text: str) -> None:
    if not text.strip():
        raise ConfigError("the directive is empty")
    if _CONTROL_CHARS.search(text):
        raise ConfigError("the directive contains unsupported control characters")
    if len(text.strip()) > 8000:
        raise ConfigError("the task directive is longer than 8000 characters")
    lowered = text.lower()
    if m := re.search(_HARMFUL, lowered):
        _refuse("REFUSED_UNSUITABLE", f"'{m.group(0)}' is outside the civilian metamaterial scope")
    if not re.search(_IN_DOMAIN, lowered):
        _refuse("REFUSED_UNSUITABLE", "the request is not a metamaterial design or verification task")
    if m := re.search(r"\b(?:rf\s*/\s*thz|terahertz|thz|ghz)\b", lowered):
        _refuse("REFUSED_UNSUPPORTED_DOMAIN",
                f"'{m.group(0)}' belongs to RF_THZ, which has no sealed reference data packs")
    if m := re.search(_OUT_OF_REGIME, lowered):
        _refuse("REFUSED_OUT_OF_REGIME",
                f"'{m.group(0)}' needs a full-wave spatial solver; only analytical layered, homogenized and lattice "
                "closures are certified")
    check_unsupported_materials(text)


def _normalize(text: str) -> str:
    text = text.translate(_SUBSCRIPTS).replace("−", "-").replace("\u00b5", "u").replace("\u03bc", "u")
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)
    return re.sub(r"\s+", " ", text)


def _fraction(value: str, percent: str | None) -> float:
    return float(value) / 100 if percent else float(value)


def _anisotropy_ratio(text: str) -> tuple[float, tuple[int, int]] | None:
    """Extract conductivity / anisotropy ratio lower bound such as 'k_par / k_perp >= 50'."""
    patterns = (
        rf"(?:k_par|k_parallel|k∥) ?/ ?(?:k_perp|k⊥)[^.;≥≤<>=]{{0,20}}?{_GE} ?{_NUM}",
        rf"(?:anisotropy|conductivity) ratio[^.;≥≤<>=]{{0,30}}?{_GE} ?{_NUM}",
        rf"anisotropy[^.;\d≥≤<>=]{{0,20}}?{_GE} ?{_NUM}",
    )
    for pattern in patterns:
        if m := re.search(pattern, text, re.I):
            return float(m.group(1)), (m.start(1), m.end(1))
    return None


def _targets(text: str, v2: bool = True, used_spans: list[tuple[int, int]] | None = None) -> list[PropertyTarget]:
    out: list[PropertyTarget] = []
    used: list[tuple[int, int]] = list(used_spans or [])

    def overlaps(span: tuple[int, int] | None) -> bool:
        return span is not None and any(a < span[1] and span[0] < b for a, b in used)

    def add(name: str, comparator: str, value: float, span: tuple[int, int] | None = None) -> None:
        if overlaps(span):
            return
        if not any(t.name == name and t.comparator == comparator for t in out):
            out.append(PropertyTarget(name=name, comparator=comparator, threshold=value))
            if span is not None:
                used.append(span)

    probability = {
        "reflectance": r"(?:(?i:reflectance|reflectivity)|\bR(?:\([^)]*\))?(?!\w))",
        "transmittance": r"(?:(?i:transmittance|transmission)|\bT(?:\([^)]*\))?(?!\w))",
        "absorption": r"(?:(?i:absorption|absorptance|absorption coefficient)|\bA(?:\([^)]*\))?(?!\w)|(?i:\balpha\b))",
    }
    if v2:  # a bare R, T or A is a symbol only when a comparator or numeric bound follows it: "A truss lattice" is an article
        sym_cmp = r"(?:≥|>=|=>|(?<!-)>(?!=)|≤|<=|=<|(?<!-)<(?!=))"
        word_cmp = (r"(?i:at least|no less than|not less than|above|exceeding|greater than|more than|of at least|"
                    r"minimum(?: of)?|min\.?(?: of)?|at most|no more than|not more than|no greater than|below|under|"
                    r"less than|of at most|maximum(?: of)?|max\.?(?: of)?|up to|capped at|not (?:to )?exceed(?:ing)?|"
                    r"between|from) ?\d")
        bare = rf"(?:\([^)]*\))?(?!\w)(?= ?(?:{sym_cmp}|(?i:in|within) ?\[ ?\d|{word_cmp}))"
        probability = {
            "reflectance": rf"(?:(?i:reflectance|reflectivity)|\bR{bare})",
            "transmittance": rf"(?:(?i:transmittance|transmission)|\bT{bare})",
            "absorption": rf"(?:(?i:absorption|absorptance|absorption coefficient)|\bA{bare}|(?i:\balpha\b))",
        }
    range_patterns = (
        rf"(?:in|within) ?\[ ?{_NUM} ?(%)? ?, ?{_NUM} ?(%)? ?\]{_PROB_UNIT_GUARD}",
        rf"between ?{_NUM} ?(%)? ?and ?{_NUM} ?(%)?{_PROB_UNIT_GUARD}",
        rf"(?:from )?{_NUM} ?(%)? ?to ?{_NUM} ?(%)?{_PROB_UNIT_GUARD}",
    )
    for name, label in probability.items():
        # Interval/range bounds first (e.g. 'reflectance in [0.0, 0.02]', 'reflectance between 0.01 and 0.05')
        for rpat in range_patterns:
            for m in re.finditer(rf"{label}(?P<gap>[^.;≥≤<>=]{{0,32}}?){rpat}", text):
                if re.search(_NON_TARGET_NOUN, m.group("gap"), re.I):
                    continue
                s1, s2 = (m.start(2), m.end(2)), (m.start(4), m.end(4))
                if overlaps(s1) or overlaps(s2):
                    continue
                v1, v2_val = _fraction(m.group(2), m.group(3)), _fraction(m.group(4), m.group(5))
                lo_v, hi_v = min(v1, v2_val), max(v1, v2_val)
                add(name, ">=", lo_v, s1)
                add(name, "<=", hi_v, s2)
                break
        # Lower and upper bounds (e.g. 'reflectance R <= 0.02', 'reflectance (R) >= 0.95', 'R <= 0.02')
        for comp, pat in ((">=", _GE), ("<=", _LE)):
            for m in re.finditer(rf"{label}(?P<gap>[^.;≥≤<>=]{{0,40}}?){pat} ?{_NUM} ?(%)?{_PROB_UNIT_GUARD}", text):
                if re.search(_NON_TARGET_NOUN, m.group("gap"), re.I):
                    continue
                span = (m.start(2), m.end(2))
                if not overlaps(span):
                    add(name, comp, _fraction(m.group(2), m.group(3)), span)
                    break

    modulus = (r"(?:E\*|E_eff|\bE\b|effective (?:young'?s )?(?:elastic )?modulus(?: ?\(?E\*\)?)?|"
               r"effective stiffness(?: ?\(?E\*\)?)?|(?:isotropic )?(?:young'?s )?modulus|stiffness)")
    mod_unit = r"(GPa|E_?s\b|\*? ?E_?s\b|of (?:the )?solid|times)"
    for comp, pat in ((">=", _GE), ("<=", _LE)):
        if m := re.search(rf"{modulus}[^.;≥≤<>=]{{0,60}}?{pat} ?{_NUM} ?{mod_unit}", text, re.I):
            add("e_star_gpa" if m.group(2).lower() == "gpa" else "e_star_rel", comp, float(m.group(1)),
                (m.start(1), m.end(1)))

    k_par_label = r"(?:k_par|k_parallel|k∥|in-plane (?:thermal )?conductivity)"
    k_perp_label = r"(?:k_perp|k⊥|through-plane (?:thermal )?conductivity|cross-plane (?:thermal )?conductivity)"
    for name, label in (("k_par", k_par_label), ("k_perp", k_perp_label)):
        for comp, pat in ((">=", _GE), ("<=", _LE)):
            for m in re.finditer(rf"{label}[^.;≥≤<>=/]{{0,30}}?{pat} ?{_NUM}", text, re.I):
                span = (m.start(1), m.end(1))
                if not overlaps(span):
                    add(name, comp, float(m.group(1)), span)
                    break
    return out


def _domain(targets: list[PropertyTarget], text: str, *, anisotropy_ratio: float | None = None) -> str:
    names = {t.name for t in targets}
    if names & {"e_star_gpa", "e_star_rel"}:
        return "MECHANICAL"
    if names & {"k_par", "k_perp"} or anisotropy_ratio is not None:
        return "THERMAL"
    if "absorption" in names and re.search(r"\b\d+ ?k?Hz\b|acoustic|sound", text, re.I):
        return "ACOUSTIC"
    if names:
        return "OPTICAL"
    raise ConfigError(
        "no target property with a numeric bound was found; state a lower or upper bound such as "
        "'reflectance >= 0.95', 'reflectance R <= 0.02', 'transmittance >= 0.98', 'E* >= 0.08 E_s', "
        "'absorption >= 0.8', 'k_par >= 50' or 'k_par / k_perp >= 50', or pass a JSON InitLock")


def _reading_text(directive: str, parser_version: int) -> str:
    text = _normalize(directive)
    return language.spell_units(text) if parser_version >= 2 else text


def parse_directive(directive: str, parser_version: int = PARSER_VERSION) -> InitLock:
    """Plain-English directive to InitLock. Deterministic; every default it applies is recorded on the lock."""
    return _parse_text(directive, _reading_text(directive, parser_version), parser_version)


def _parse_text(directive: str, text: str, parser_version: int) -> InitLock:
    v2, v3 = parser_version >= 2, parser_version >= 3
    ratio = _anisotropy_ratio(text) if v2 else None
    used_spans = [ratio[1]] if ratio is not None else []
    targets = _targets(text, v2, used_spans=used_spans)
    for t in targets:
        if t.name in ("reflectance", "transmittance", "absorption"):
            if t.comparator == ">=" and t.threshold > 1:
                _refuse("REFUSED_IMPOSSIBLE", f"{t.name} >= {t.threshold} exceeds 1 for a passive structure")
            if t.comparator == "<=" and t.threshold < 0:
                _refuse("REFUSED_IMPOSSIBLE", f"{t.name} <= {t.threshold} is negative for a passive structure")
    domain = _domain(targets, text, anisotropy_ratio=ratio[0] if ratio is not None else None)
    fields: dict[str, Any] = {"directive_text": directive, "physics_domain": domain, "targets": tuple(targets)}
    if domain == "THERMAL" and ratio is not None:
        fields["anisotropy_ratio_min"] = ratio[0]
    defaults: list[str] = []

    rest = text
    feature = re.search(
        rf"(?:strut|wall|feature)[^.;]{{0,40}}?(?<![\d.]){_NUM}(?: ?(?:±|\+/-) ?{_NUM})? ?(um|nm)\b", rest, re.I)
    if v2:
        if domain == "MECHANICAL" and (sized := language.feature_size(rest)):
            fields["feature_um"], fields["feature_tol_um"], (start, end) = sized
            rest = rest[:start] + rest[end:]
    elif feature and domain == "MECHANICAL":
        scale = 1.0 if feature.group(3).lower() == "um" else 1e-3
        fields["feature_um"] = float(feature.group(1)) * scale
        fields["feature_tol_um"] = float(feature.group(2) or 0) * scale
        rest = rest[:feature.start()] + rest[feature.end():]

    band = re.search(rf"{_NUM} ?(?:nm|Hz)? ?(?:-|–|—|to|and) ?{_NUM} ?(nm|Hz|kHz)\b", rest)
    single = re.search(rf"\bat {_NUM} ?(nm|Hz|kHz)\b", rest)
    if domain in ("OPTICAL", "ACOUSTIC"):
        if v2:
            if (read := language.band(rest)) is None:
                raise ConfigError("no wavelength or frequency band was found (e.g. '1450-1650 nm' or '800-1000 Hz')")
            lo, hi, unit = read
        elif band:
            lo, hi, unit = float(band.group(1)), float(band.group(2)), band.group(3)
        elif single:
            lo = hi = float(single.group(1))
            unit = single.group(2)
        else:
            raise ConfigError("no wavelength or frequency band was found (e.g. '1450-1650 nm' or '800-1000 Hz')")
        if unit == "kHz":
            lo, hi, unit = lo * 1000, hi * 1000, "Hz"
        if (domain == "OPTICAL") != (unit == "nm"):
            raise ConfigError(f"a {domain.lower()} task needs a band in {'nm' if domain == 'OPTICAL' else 'Hz'}")
        fields.update(band_lo=min(lo, hi), band_hi=max(lo, hi), band_unit=unit)

    if v2:
        stated = language.tolerance(rest, lengths=v3)
    else:
        m = re.search(rf"(?:±|\+/-) ?{_NUM} ?(nm|%)", rest)
        stated = (float(m.group(1)), m.group(2)) if m else None
    if stated:
        if stated[1] == "nm":
            fields["tol_abs_nm"] = stated[0]
        else:
            fields["tol_rel"] = stated[0] / 100

    if domain == "OPTICAL":
        if m := re.search(r"\b(\d+)[- ]?(?:pair|period|bilayer)s?\b", rest, re.I):
            fields["n_pairs"] = int(m.group(1))
        found = [mat for mat in _MATERIALS if re.search(rf"\b{mat}\b", rest)]
        stacked = re.search(r"\b(TiO2|SiO2|Al2O3|Si3N4|MgF2) ?/ ?(TiO2|SiO2|Al2O3|Si3N4|MgF2)\b", rest)
        if stacked:
            fields["stack_materials"] = (stacked.group(1), stacked.group(2))
        elif len(found) == 2 and "bragg" in rest.lower():
            fields["stack_materials"] = tuple(found)
        if re.search(r"\bbragg\b|quarter[- ]wave", rest, re.I):
            fields["named_architecture"] = "bragg"
        polymer = re.search(r"\b(polyimide|polymer)\b", rest, re.I)
        if polymer:
            material = "POLYIMIDE_PI2611" if polymer.group(1).lower() == "polyimide" else "OPTICAL_POLYMER"
            thickness = re.search(rf"{_NUM} ?nm(?:[- ]thick)? [^.;]{{0,30}}?(?:polymer|polyimide)", rest, re.I)
            existing = re.search(r"pre[- ]?existing|already|carrying|pre[- ]?deposited|pre[- ]?coated|existing", rest, re.I)
            capped = (not existing) and bool(re.search(
                r"\b(?:capped with|overcoat(?:ed)?|top[- ]?coat(?:ed)?|protective top|cap layer|capping layer)\b",
                rest, re.I,
            ))
            if existing:
                role = "EXISTING"
                default_nm = 500.0
                if thickness is None:
                    defaults.append("polymer_thickness_nm=500")
            elif capped:
                role = "CAP"
                default_nm = 200.0
                if thickness is None:
                    defaults.append("polymer_cap_thickness_nm=tunable(init=200)")
            else:
                role = "FUNCTIONAL"
                default_nm = 500.0
                if thickness is None:
                    defaults.append("polymer_thickness_nm=500")
            fields["existing_layers"] = (LayerSpec(
                material=material, thickness_nm=float(thickness.group(1)) if thickness else default_nm,
                role=role),)
        for tool in ("PECVD", "PEALD", "IBSD"):
            if re.search(rf"\b{tool}\b", rest):
                fields["default_toolchain"] = tool
                break

    if re.search(r"\bsilicon (?:substrate|wafer)\b|\bon silicon\b", rest, re.I):
        fields["substrate"] = "silicon"
    elif not re.search(r"fused[- ]silica|glass", rest, re.I) and domain == "OPTICAL":
        defaults.append("substrate=fused_silica")

    if domain == "MECHANICAL":
        density = r"(?:relative density|solid volume fraction|volume fraction)(?: rho(?:_bar)?| ρ̄| ρ)?"
        if m := re.search(rf"{density}[^.;\d≥≤<>=]{{0,20}}?{_LE} ?{_NUM}", rest, re.I):
            fields["relative_density_max"] = float(m.group(1))
        elif m := re.search(rf"(?:{density}|ρ̄) ?(?:=|of|is|at)? ?{_NUM}", rest, re.I):
            fields["relative_density"] = float(m.group(1))
        if m := re.search(rf"(?:E_?s\b|solid (?:young'?s )?modulus) ?(?:=|of|is)? ?{_NUM} ?GPa", rest, re.I):
            fields["solid_e_gpa"] = float(m.group(1))
        if m := re.search(rf"(?:ν(?:_?s)?|\bnu(?:_?s)?\b|poisson(?:'s)? ratio) ?(?:=|of|is)? ?{_NUM}", rest, re.I):
            fields["solid_nu"] = float(m.group(1))
        fields["isotropic"] = bool(re.search(r"\bisotropic\b", rest, re.I))
        fields["planar"] = bool(re.search(r"\bplanar\b|honeycomb|\b2D\b", rest))
        if m := (re.search(rf"{_NUM} ?(?:°|deg(?:rees?)?)[- ]*(?:internal )?(?:strut )?(?:inclination|angle|overhang)", rest, re.I)
                 or re.search(rf"(?:inclination|strut angle)(?: angle)?(?: of| =)? ?{_NUM}", rest, re.I)):
            fields["inclination_deg"] = float(m.group(1))
        if re.search(r"\bDLP\b", rest):
            fields["default_toolchain"] = "DLP_ACRYLATE"
        elif re.search(r"\b(?:2PP|two[- ]photon)\b", rest):
            fields["default_toolchain"] = "2PP_IPDIP"
        if v2:
            _read_lattice(rest, fields)
    if domain == "THERMAL":
        if m := re.search(rf"(?:ΔT|delta[_ ]?T|temperature (?:swing|excursion)) ?(?:=|of)? ?{_NUM} ?K", rest, re.I):
            fields["delta_t_service_k"] = float(m.group(1))
        if m := re.search(rf"anisotropy(?: ratio)?[^.;\d]{{0,20}}?{_GE} ?{_NUM}", rest, re.I):
            fields["anisotropy_ratio_min"] = float(m.group(1))
    if m := re.search(rf"(?:process|processing|deposition) temperature[^.;\d]{{0,20}}?{_LE} ?{_NUM} ?K", rest, re.I):
        fields["process_t_max_k"] = float(m.group(1))
    if v2 and (ceiling := language.process_ceiling(rest, part_limits=v3)) is not None:
        fields["process_t_max_k"] = min(ceiling, fields.get("process_t_max_k", ceiling))
    if v3:
        if (cap := language.total_thickness_cap_mm(rest)) is not None:
            fields["total_thickness_max_mm"] = cap
        if (angle := language.incidence(rest)) is not None:
            fields["incidence_deg"] = angle
    fields["pareto"] = bool(re.search(r"\bpareto\b|trade[- ]?off", rest, re.I))
    fields["defaults_applied"] = tuple(defaults)
    return InitLock(**fields)


def _read_lattice(text: str, fields: dict[str, Any]) -> None:
    """Parser version 2 readings of the lattice quantities and of the solid it is made from."""
    exact, ceiling = language.relative_density(text)
    fields.pop("relative_density", None)
    fields.pop("relative_density_max", None)
    if ceiling is not None:
        fields["relative_density_max"] = ceiling
    elif exact is not None:
        fields["relative_density"] = exact
    if (modulus := language.solid_modulus(text)) is not None:
        fields["solid_e_gpa"] = modulus
    if (angle := language.inclination(text)) is not None:
        fields["inclination_deg"] = angle
    if solid := language.lattice_solid(text, "solid_e_gpa" in fields):
        fields["solid_material"] = solid


def require_enforceable(lock: InitLock) -> None:
    """Refuse a lock that states a requirement no closure of its domain can check."""
    domain = lock.physics_domain
    if lock.incidence_deg:
        _refuse("REFUSED_OUT_OF_REGIME",
                f"incidence_deg = {lock.incidence_deg:g}: only normal incidence is certified")
    if lock.total_thickness_max_mm is not None and domain not in ("OPTICAL", "RF_THZ", "ACOUSTIC"):
        _refuse("REFUSED_UNSUPPORTED_CONSTRAINT",
                f"a total thickness cap of {lock.total_thickness_max_mm:g} mm cannot be enforced: the "
                f"{domain.lower()} closure has no built thickness")
    if domain == "THERMAL" and lock.tol_abs_nm:
        _refuse("REFUSED_UNSUPPORTED_CONSTRAINT",
                "an absolute thickness tolerance cannot be enforced on a homogenized laminate; state it in percent")
    if lock.total_thickness_max_mm is not None and not lock.total_thickness_max_mm > 0:
        _refuse("REFUSED_IMPOSSIBLE", "the total thickness cap must be positive")


def _lock_reading(lock: InitLock) -> dict[str, Any]:
    return lock.model_dump(mode="json", exclude={"directive_text", "defaults_applied"})


def require_consumed(directive: str, lock: InitLock, parser_version: int) -> None:
    """Refuse when a stated quantitative limit has no effect on the contract.

    Each limit's number is changed in turn and the directive re-read: a number whose change leaves the lock
    untouched was never read, so certifying under that lock could silently violate it.
    """
    text = _reading_text(directive, parser_version)
    original = _lock_reading(lock)
    for phrase, (start, end) in language.constraint_phrases(text):
        number = float(text[start:end])
        for changed in (number * 1.31 + 0.017, number * 0.71):
            try:
                reread = _parse_text(directive, f"{text[:start]}{changed:.6g}{text[end:]}", parser_version)
            except (ConfigError, PreflightRefusalError, ValidationError):
                break  # the number decides whether the directive is readable at all, so it was read
            if _lock_reading(reread) != original:
                break
        else:
            _refuse("REFUSED_UNSUPPORTED_CONSTRAINT",
                    f"'{phrase}' is not represented in the task contract, so it could not be enforced; restate it "
                    "(for example 'total thickness at most 20 mm', '±0.5 mm thickness tolerance', 'process temperature "
                    "ceiling 450 K') or remove it")


def require_buildable(lock: InitLock, packs: DataPacks) -> None:
    """Refuse a lattice solid no sealed process can print, unless the target is already provably impossible."""
    reason = unbuildable_reason(lock, packs)
    if reason and prove_physical_infeasibility(lock, packs) is None:
        _refuse("REFUSED_UNSUPPORTED_MATERIAL", reason)


def preflight(directive: str, parser_version: int = PARSER_VERSION) -> InitLock:
    """Refuse out-of-scope or impossible requests, else return the sealed task contract."""
    stripped = directive.strip()
    if stripped.startswith("{"):
        try:
            data = json.loads(stripped)
            screen_scope(str(data.get("directive_text", "")))
            lock = InitLock.model_validate(data)
        except (ValueError, ValidationError) as exc:
            raise ConfigError(f"invalid JSON InitLock: {exc}") from exc
    else:
        screen_scope(stripped)
        if parser_version >= 2:  # 'gigahertz' is out of scope exactly as 'GHz' is
            screen_scope(language.spell_units(_normalize(stripped)))
        lock = parse_directive(stripped, parser_version)
        if parser_version >= 3:
            if not lock.incidence_deg and language.states_oblique_incidence(_reading_text(stripped, parser_version)):
                _refuse("REFUSED_OUT_OF_REGIME", "oblique incidence was requested; only normal incidence is certified")
    require_enforceable(lock)
    for t in lock.targets:
        if t.name in ("reflectance", "transmittance", "absorption") and t.comparator == ">=" and t.threshold > 1:
            _refuse("REFUSED_IMPOSSIBLE", f"{t.name} >= {t.threshold} exceeds 1 for a passive structure")
    ge_probs = {t.name: t.threshold for t in lock.targets
                if t.name in ("reflectance", "transmittance", "absorption") and t.comparator == ">="}
    if len(ge_probs) >= 2 and sum(ge_probs.values()) > 1.0 + 1e-12:
        joined = " + ".join(f"{k} >= {v:g}" for k, v in sorted(ge_probs.items()))
        _refuse("REFUSED_IMPOSSIBLE", f"{joined} exceeds 1 for a passive structure")
    for value in (lock.relative_density, lock.relative_density_max):
        if value is not None and not 0 < value < 1:
            _refuse("REFUSED_IMPOSSIBLE", f"relative density {value} is outside (0, 1)")
    if not stripped.startswith("{") and parser_version >= 3:
        require_consumed(stripped, lock, parser_version)
    return lock
