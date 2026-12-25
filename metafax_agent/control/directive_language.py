"""Phrase-level reading of an English directive: spelled-out units, material roles and process ceilings.

Used by parser version 2 and later; laminate and absorber materials only by version 3. An older version never calls what
a newer one added, so a sealed workspace re-reads identically at audit.
Everything here is deterministic pattern matching; nothing is guessed, and an ambiguous material is reported.
"""

from __future__ import annotations

import re

from metafax_agent.schemas.errors import ConfigError, PreflightRefusalError

_NUM = r"(\d+(?:\.\d+)?)"
_UNIT_WORDS = (
    (r"\bmicro-?met(?:er|re)s?\b|\bmicrons?\b", "um"),
    (r"\bnano-?met(?:er|re)s?\b", "nm"),
    (r"\bmilli-?met(?:er|re)s?\b", "mm"),
    (r"\bgiga-?pascals?\b", "GPa"),
    (r"\bmega-?pascals?\b", "MPa"),
    (r"\bkilo-?hertz\b", "kHz"),
    (r"\bgiga-?hertz\b", "GHz"),
    (r"\bhertz\b", "Hz"),
    (r"\b(?:degrees? )?kelvins?\b", "K"),
    (r"\bplus[- ](?:or|/)[- ]?minus\b|\bplus/minus\b", "±"),
)


def spell_units(text: str) -> str:
    """Rewrite spelled-out units as symbols ('50 micrometers' -> '50 um'); quantities are never altered."""
    text = text.replace("\u2019", "'")
    text = re.sub(rf"{_NUM} ?(?:°C|degrees? (?:Celsius|C\b)|deg C\b)",
                  lambda m: f"{float(m.group(1)) + 273.15:g} K", text)
    for pattern, symbol in _UNIT_WORDS:
        text = re.sub(pattern, symbol, text, flags=re.I)
    text = re.sub(r"(?<=\d) ?-?percent\b", "%", text, flags=re.I)
    return re.sub(r"(?<=\d)[ -]?degrees?\b", " deg", text, flags=re.I)


# ------------------------------------------------------------------------------------------------ process ceiling
_AT_MOST = (r"(?:≤|<=|<|=|of|is|at|at most|no more than|not more than|below|under|up to|of at most|not (?:to )?exceed(?:ing)?|"
            r"capped at|limited to|must not exceed|stays? below|remains? (?:below|under))")
_PROCESS = r"(?:process|processing|deposition|fabrication)"
_LIMIT = r"(?:ceiling|limit|budget|cap|maximum)"
_CEILINGS = (
    rf"{_PROCESS} temperatures?[^.;\d]{{0,30}}?{_NUM} ?K\b",
    rf"(?<!service )(?<!operating )(?:{_PROCESS}|thermal|temperature)(?: temperature| thermal)? {_LIMIT}"
    rf"(?: {_AT_MOST})? ?{_NUM} ?K\b",
    rf"{_NUM} ?K (?:thermal |temperature |{_PROCESS} ){{0,2}}(?:{_PROCESS} |thermal )(?:temperature )?{_LIMIT}\b",
    rf"(?:processed|fabricated|printed|deposited) (?:at )?{_AT_MOST} ?{_NUM} ?K\b",
)


def process_ceiling(text: str) -> float | None:
    """The tightest process temperature ceiling the directive states, or None."""
    found = []
    for pattern in _CEILINGS:
        for m in re.finditer(pattern, text, re.I):
            if not re.search(r"(?:at least|above|>=|≥|minimum) ?$", text[:m.start(1)], re.I):
                found.append(float(m.group(1)))
    return min(found, default=None)


# ------------------------------------------------------------------------------------------------ lattice quantities
_CELL = r"(?![- ]?(?:(?:cubic|periodic|square|repeating|lattice)[- ])?(?:unit[- ]cell|cell|period|pitch|constant|cube|sample|part)\b)"
_FEATURE_AFTER = (
    rf"(?:strut|wall|feature)[^.;]{{0,40}}?(?<![\d.]){_NUM}(?: ?(?:±|\+/-) ?{_NUM})? ?(um|nm)\b{_CELL}",
    rf"(?:feature|strut|wall)[- ](?:size|dimension|diameter|thickness|width)[^.;\d]{{0,30}}?{_NUM}"
    rf"(?: ?(?:±|\+/-) ?{_NUM})? ?(mm)\b{_CELL}",
    rf"(?<![\d.]){_NUM}(?: ?(?:±|\+/-) ?{_NUM})? ?(um|nm|mm)[- ](?:(?:minimum|min\.?|thick|wide|diameter) )?"
    rf"(?:strut|wall|feature)s?\b",
)
_TO_UM = {"um": 1.0, "nm": 1e-3, "mm": 1e3}


def feature_size(text: str) -> tuple[float, float, tuple[int, int]] | None:
    """(size_um, tolerance_um, span) of the minimum strut or wall dimension."""
    for pattern in _FEATURE_AFTER:
        if m := re.search(pattern, text, re.I):
            scale = _TO_UM[m.group(3).lower()]
            return float(m.group(1)) * scale, float(m.group(2) or 0) * scale, m.span()
    return None


_DENSITY = r"(?:relative[- ]densit(?:y|ies)|solid volume fraction|volume fraction)(?: rho(?:_bar)?| ρ̄| ρ)?"
_RHO = r"(?:\brho(?:_bar)?\b|ρ̄|\bρ\b)"
_CAP = (r"(?:≤|<=|<|at most|no more than|not more than|no greater than|below|under|up to|not (?:to )?exceed(?:ing)?|"
        r"of at most|capped at|limited to)")


def relative_density(text: str) -> tuple[float | None, float | None]:
    """(exact value, upper bound). A mass density such as 'rho = 2200 kg/m3' is not a relative density."""
    label = rf"(?:{_DENSITY}|{_RHO})"

    def value(m: re.Match) -> float | None:
        number = float(m.group(1)) / (100 if m.group(2) else 1)
        return number if number < 1 else None

    tail = rf"{_NUM}(?!\d|\.\d) ?(%)?(?! ?kg| ?g/)"
    for pattern in (rf"{label}[^.;\d≥≤<>=]{{0,20}}?{_CAP} ?{tail}", rf"(?:maximum|max\.?) {label} (?:of |= )?{tail}"):
        for m in re.finditer(pattern, text, re.I):
            if (v := value(m)) is not None:
                return None, v
    for pattern in (rf"{label} ?(?:=|of|is|at|fixed at)? ?{tail}", rf"{_NUM} ?(%) {_DENSITY}"):
        for m in re.finditer(pattern, text, re.I):
            if (v := value(m)) is not None:
                return v, None
    return None, None


def solid_modulus(text: str) -> float | None:
    label = (r"(?:E_?s\b|(?:solid|parent|base|constituent)(?: material)?(?:'s)? (?:young's |youngs |young |elastic )?"
             r"modulus(?: E_?s)?)")
    m = re.search(rf"{label} ?(?:=|of|is)? ?{_NUM} ?GPa", text, re.I)
    return float(m.group(1)) if m else None


def inclination(text: str) -> float | None:
    angle = rf"{_NUM} ?(?:°|deg\b)"
    for pattern in (
        rf"{angle}[- ]*(?:minimum )?(?:internal )?(?:strut )?(?:inclination|angle|overhang)",
        rf"(?:inclination|strut angle|overhang)(?: angle)?(?: of| =| is)? ?{_NUM}",
        rf"inclined (?:at )?{angle}",
    ):
        if m := re.search(pattern, text, re.I):
            return float(m.group(1))
    return None


# ------------------------------------------------------------------------------------------------ lattice solid
_SOLID_WORDS = (
    ("fused_silica", r"fused[- _]silica|silica(?: glass)?|fused quartz|quartz|silicon dioxide|SiO2|glass"),
    ("POSS_SILICA", r"POSS(?:[- _]silica| glass)?"),
    ("Al2O3", r"alumina|alumin(?:i)?um oxide|Al2O3|sapphire"),
    ("TiO2", r"titania|titanium dioxide|TiO2"),
    ("Si3N4", r"silicon nitride|Si3N4"),
    ("Si", r"(?:poly)?silicon"),
    ("COPPER", r"copper"),
    ("Al", r"alumin(?:i)?um"),
    ("IPDIP", r"IP-?Dip"),
    ("ACRYLATE", r"acrylate"),
    ("SU8", r"SU-?8"),
    ("PDMS", r"PDMS"),
    ("POLYIMIDE_PI2611", r"polyimide"),
)
_CLASS_WORDS = (("ceramic", r"ceramic"), ("polymer", r"polymer(?:ic)?|photopolymer|resin"), ("metal", r"metal(?:lic)?"))
_UNSEALED = (r"(?:stainless )?steel|titanium|nickel|inconel|magnesium|carbon(?: fib(?:er|re))?|graphene|diamond|zirconia|"
             r"silicon carbide|SiC|PLA|ABS|nylon|PEEK|rubber|wood|concrete|hydrogel|tungsten|gold|silver|cellulose")
_BODY = r"(?:lattices?|truss(?:es)?|struts?|foams?|honeycombs?|metamaterials?|architectures?|cellular (?:solid|structure))"
_SUBSTRATE_PHRASE = (r"(?:\b(?:on|atop|onto) (?:a |an |the )?(?:[\w-]+ ){0,3}?(?:substrate|wafer)\b)|"
                     r"(?:\b(?:on|atop|onto) (?:a |an |the )?(?:fused[- ]silica|silica|silicon|glass|quartz)\b)|"
                     r"(?:\b(?:fused[- ]silica|silica|silicon|glass|quartz) (?:substrate|wafer)s?\b)")


def _strip_other_roles(text: str) -> str:
    """Remove substrate and coating mentions, which name other parts of the device than the lattice solid."""
    words = "|".join(w for _, w in _SOLID_WORDS)
    text = re.sub(_SUBSTRATE_PHRASE, " ", text, flags=re.I)
    text = re.sub(rf"\b(?:coated (?:in|with)|with (?:a |an )?(?:conformal |thin )?) ?(?:\d+ ?nm (?:of )?)?(?:{words})"
                  rf"(?: (?:conformal |thin )?(?:coating|film|layer|shell))", " ", text, flags=re.I)
    text = re.sub(rf"\bcoated (?:in|with) (?:\d+ ?nm (?:of )?)?(?:{words})\b", " ", text, flags=re.I)
    return re.sub(rf"\b(?:{words})[- ](?:coating|coated|passivation)\b", " ", text, flags=re.I)


def lattice_solid(text: str, modulus_stated: bool) -> str | None:
    """The one solid the directive builds the lattice from, or a material class word; None when it names none.

    A class word ('ceramic', 'polymer', 'metal') binds only when no modulus is stated, because a stated modulus
    already decides which sealed solids can stand in.
    """
    rest = _strip_other_roles(text)
    unsealed = (re.search(rf"\b({_UNSEALED})\b(?:[- ](?:alloy|based))?[- ](?:[\w-]+[- ]){{0,2}}?{_BODY}", rest, re.I)
                or re.search(rf"{_BODY} (?:made |printed |fabricated )?(?:of|from|in|out of) ({_UNSEALED})\b", rest, re.I))
    if unsealed:
        raise PreflightRefusalError("REFUSED_UNSUPPORTED_MATERIAL",
                                    f"material '{unsealed.group(1)}' is not present in the sealed data packs")
    found: dict[str, str] = {}
    taken: list[tuple[int, int]] = []
    for material, words in _SOLID_WORDS:
        for m in re.finditer(rf"\b(?:{words})\b", rest, re.I):
            if not any(a < m.end() and m.start() < b for a, b in taken):
                taken.append(m.span())
                found.setdefault(material, m.group(0))
    if "fused_silica" in found and "POSS_SILICA" in found:
        del found["fused_silica"]  # 'POSS silica glass' names one solid
    if len(found) > 1:
        raise ConfigError(f"the directive names more than one lattice solid ({', '.join(sorted(found.values()))}); "
                          "state one, or say which is the substrate or coating")
    if found:
        return next(iter(found))
    if not modulus_stated:
        for name, words in _CLASS_WORDS:
            if re.search(rf"\b(?:{words})\b[- ](?:[\w-]+[- ]){{0,2}}?{_BODY}", rest, re.I):
                return name
    return None


# ------------------------------------------------------------------------------------------------ band and tolerance
_BAND_UNIT = r"(nm|um|kHz|Hz)"
_SCALE = {"nm": (1.0, "nm"), "um": (1000.0, "nm"), "Hz": (1.0, "Hz"), "kHz": (1000.0, "Hz")}


def band(text: str) -> tuple[float, float, str] | None:
    """(low, high, 'nm' or 'Hz'). Each end keeps its own unit, so '800 Hz to 1.2 kHz' is 800-1200 Hz."""
    if m := re.search(rf"{_NUM} ?{_BAND_UNIT}? ?(?:-|–|—|to|and) ?{_NUM} ?{_BAND_UNIT}\b", text):
        first, second = _SCALE[m.group(2) or m.group(4)], _SCALE[m.group(4)]
        if first[1] == second[1]:
            lo, hi = float(m.group(1)) * first[0], float(m.group(3)) * second[0]
            return min(lo, hi), max(lo, hi), second[1]
    if m := re.search(rf"\bat {_NUM} ?{_BAND_UNIT}\b", text):
        scale, unit = _SCALE[m.group(2)]
        return float(m.group(1)) * scale, float(m.group(1)) * scale, unit
    return None


def tolerance(text: str) -> tuple[float, str] | None:
    """(value, 'nm' or '%') of a fabrication tolerance, with or without a ± sign."""
    for pattern in (
        rf"(?:±|\+/-) ?{_NUM} ?(nm|%)",
        rf"{_NUM} ?(nm|%)[- ](?:(?:per[- ]layer|thickness|fabrication|manufacturing|layer)[- ]){{0,2}}tolerance",
        rf"tolerances? (?:(?:of|=|is|at|within) ){{1,2}}{_NUM} ?(nm|%)",
    ):
        if m := re.search(pattern, text, re.I):
            return float(m.group(1)), m.group(2)
    return None


# ------------------------------------------------------------------------------ laminate and absorber materials (v3)
_LAMINATE_WORDS = (
    ("SiO2", r"fused[- _]silica|silica(?: glass)?|fused quartz|quartz|silicon dioxide|SiO2|glass(?![- ]transition)"),
    *((name, words) for name, words in _SOLID_WORDS if name not in ("fused_silica", "Si", "Al", "PDMS")),
    ("Si", r"(?:poly)?silicon|(?-i:Si)"),
    ("Al", r"alumin(?:i)?um|(?-i:Al)"),
    ("COPPER", r"(?-i:Cu)"),
    ("PDMS", r"PDMS(?:[- ]silicone(?: rubber| elastomer)?)?|polydimethylsiloxane"),
    ("MgF2", r"MgF2|magnesium fluoride"),
    ("OPTICAL_POLYMER", r"optical[- _]polymer"),
)
_ABSORBER_WORDS = (
    ("MELAMINE_FOAM", r"(?:melamine|basotect)(?:[- _](?:resin|based|acoustic|open[- ]cell))*(?:[- _]foam)?"),
    ("POLYURETHANE_FOAM", r"(?:polyurethane|(?-i:PUR?)(?=[- ]foam))(?:[- _](?:based|acoustic|open[- ]cell))*(?:[- _]foam)?"),
    ("PRINTED_GYROID", r"(?:printed[- _])?gyroid"),
    ("PRINTED_LABYRINTH", r"(?:printed[- _])?labyrinth(?:ine)?"),
    ("ACRYLATE", r"acrylate"),
)
"""ACRYLATE is what the sealed process prints both printed absorbers from, so naming it adds no constraint."""
_NOT_SEALED = (
    rf"{_UNSEALED}|(?-i:SiC|PLA|ABS|PET|PTFE|PMMA|PVC|AlN|GaN|GaAs|EPS|EPDM|h-?BN)|boron nitride|alumin(?:i)?um nitride|"
    r"gallium (?:nitride|arsenide)|germanium|carbon (?:nanotubes?|foam|black)|graphite|silver|gold|brass|bronze|iron|"
    r"platinum|chromium|zinc|indium|invar|kovar|epoxy|FR-?4|teflon|acrylic|silicone(?: rubber| elastomer)?|neoprene|"
    r"paraffin|mica|polyethylene|polypropylene|polystyrene|polyester|cotton|hemp|basalt|kevlar|aramid|cork|felt|"
    r"glass[- ]?(?:wool|fib(?:er|re)s?)|fib(?:er|re)[- ]?glass|(?:mineral|rock|stone|slag)[- ]?wool|wool|"
    r"(?:silica )?aerogels?|foams?"
)
_ANY_MATERIAL = "|".join(
    [w for _, w in _LAMINATE_WORDS] + [w for _, w in _ABSORBER_WORDS] + [_NOT_SEALED]
    + [w for _, w in _CLASS_WORDS])
_WORD = r"(?:(?!(?:with|and|of|made|using|from|for|that|which)\b)[\w.-]+ )"
_ARTICLE = r"(?:(?:a|an|the) )?"
_MOUNT = (r"(?:backed (?:by|with)|mounted (?:on|to|against)|bonded (?:on)?to|attached to|fixed to|glued to|applied to|"
          r"placed (?:on|against)|on top of|against|behind|in front of)")
_BASE = r"(?:substrate|wafer|backing(?:[- ](?:plate|panel|wall|layer))?|back[- ]?plate)"
_SURROUNDING = r"(?:wall|panel|plate|sheet|surface|support|frame|heat[- ]?(?:sink|spreader)|chip|die|enclosure|housing)"
_COOLED = r"(?:chip|die|processor|electronics|photonics|device|package|module|enclosure|housing|heat[- ]?sink)s?"
_OTHER_ROLES = (
    rf"\b{_BASE}(?: is| of| made of| made from|:) {_ARTICLE}(?:rigid )?(?:{_ANY_MATERIAL})\b",
    rf"\b(?:on|atop|onto|upon|over|with|{_MOUNT}) {_ARTICLE}{_WORD}{{0,3}}?{_BASE}s?\b",
    rf"\b{_MOUNT} {_ARTICLE}(?:{_WORD}{{0,3}}?{_SURROUNDING}s?\b|(?:rigid |solid )?(?:{_ANY_MATERIAL})\b)",
    rf"\bfor {_ARTICLE}{_WORD}{{0,3}}?{_COOLED}\b",
    # '(?<!and )' and '(?<![/-])': in 'copper/PDMS heat sink' the heat sink is the design, not its surroundings
    rf"(?<![/-])(?<!and )\b(?:{_ANY_MATERIAL})[- ](?:{_BASE}|backed|wall|ceiling|floor|{_COOLED})s?\b",
    r"(?<!based )\b(?:on|atop|onto) (?:a |an |the )?(?:fused[- ]silica|silica|silicon|glass|quartz)\b",
)
_POROUS = r"\b(?:foams?|wool|felt|fib(?:er|re)s?|aerogels?)\b"
"""Behind or under a sound absorber, a porous material is another absorbing layer, never a rigid backing."""
_EXCLUDING = (r"\b(?:without|no|not(?: using| use)?|avoid(?:ing|s)?|instead of|rather than|free of|excluding|except)"
              r"(?: (?:any|a|an|the|using|use of))* ?$")
_CLASS_EXCLUDED = r"\b(?:(metal|polymer)[- ]free|(?:without|no|free of) (?:any )?(metal|polymer)s?\b)"


def _refuse_material(reason: str) -> None:
    raise PreflightRefusalError("REFUSED_UNSUPPORTED_MATERIAL", reason)


def _named_materials(
    text: str, table: tuple[tuple[str, str], ...], keep: str = "(?!)",
) -> tuple[dict[str, str], dict[str, str], str]:
    """(asked for, excluded, remaining text), each dict mapping a material to the words used, in order of mention.

    Substrate, backing and surrounding-structure mentions are removed first: they are not the design material. A mention
    matching `keep` is part of the design wherever it stands.
    A material outside the table maps to '?words'. The longest match wins, so 'silicon carbide' is never 'silicon'.
    """
    for pattern in _OTHER_ROLES:
        text = re.sub(pattern, lambda m: m.group(0) if re.search(keep, m.group(0), re.I) else " ", text, flags=re.I)
    spans = []
    for name, words in (*table, *((None, w) for w in (_NOT_SEALED, *(w for _, w in _LAMINATE_WORDS)))):
        spans += [(m.start(), m.end(), name, m.group(0))
                  for m in re.finditer(rf"(?<![A-Za-z0-9])(?:{words})(?![A-Za-z0-9])", text, re.I)]
    taken: list[tuple[int, int, str | None, str]] = []
    for span in sorted(spans, key=lambda s: (s[0] - s[1], s[2] is None, s[0])):  # longest, then the table's own reading
        if not any(a < span[1] and span[0] < b for a, b, *_ in taken):
            taken.append(span)
    asked: dict[str, str] = {}
    excluded: dict[str, str] = {}
    for start, end, name, words in sorted(taken):
        negated = re.search(_EXCLUDING, text[:start], re.I) or re.match(r"[- ]free\b", text[end:], re.I)
        (excluded if negated else asked).setdefault(name or f"?{words.lower()}", words)
    return asked, excluded, text


def laminate_materials(text: str) -> tuple[str, ...]:
    """The two constituents the directive builds a thermal laminate from, or () when it leaves them open."""
    asked, excluded, rest = _named_materials(text, _LAMINATE_WORDS)
    if outside := [words for name, words in asked.items() if name.startswith("?")]:
        _refuse_material(f"'{outside[0]}' is not a dense solid in the sealed data packs, so it cannot be a laminate layer")
    if re.search(r"\bair[- ](?:gap|layer)s?\b|\w/air\b|\bair/\w", rest, re.I):
        _refuse_material("air is not a solid constituent; a sealed thermal laminate has two solid layers")
    named = ", ".join(asked.values())
    if len(asked) == 1:
        _refuse_material(f"a thermal laminate has two constituents but the directive names only {named}; name both "
                         "(for example 'Si/SiO2') or neither")
    if len(asked) > 2:
        _refuse_material(f"the directive names more than two laminate materials ({named}); a sealed laminate has two "
                         "layers and no coating or interlayer")
    if asked:
        return tuple(asked)
    default = {"COPPER": "metal", "PDMS": "polymer"}  # the reference family used when no material is named
    gone = {name for pair in re.findall(_CLASS_EXCLUDED, rest, re.I) for name in pair if name}
    if any(name in excluded or kind in gone for name, kind in default.items()):
        _refuse_material("the directive excludes a constituent of the only reference laminate (copper/PDMS); name the "
                         "two materials to use instead")
    if m := re.search(r"\b(ceramic|all[- ](?:metal(?:lic)?|polymer(?:ic)?))\b", rest, re.I):
        _refuse_material(f"'{m.group(1)}' rules out the reference copper/PDMS laminate; name the two materials to use")
    return ()


def absorber_material(text: str) -> tuple[str, ...]:
    """The material the directive builds a sound absorber from, as a 1-tuple, or () when it leaves it open."""
    asked, excluded, rest = _named_materials(text, _ABSORBER_WORDS, keep=_POROUS)
    asked.pop("ACRYLATE", None)
    if outside := [words for name, words in asked.items() if name.startswith("?") or name not in dict(_ABSORBER_WORDS)]:
        _refuse_material(f"'{outside[0]}' has no sealed acoustic (porous-absorber) record or process")
    if len(asked) > 1:
        _refuse_material(f"the directive names more than one absorber material ({', '.join(asked.values())}); a sealed "
                         "absorber is a single layer of one material")
    if asked:
        return tuple(asked)
    if any(name.startswith("PRINTED_") or name == "ACRYLATE" for name in excluded):
        _refuse_material("the directive excludes a sealed absorber without naming the one to use")
    if m := re.search(r"\b(ceramic|metal(?:lic)?)\b", rest, re.I):
        _refuse_material(f"no sealed acoustic record or process covers a {m.group(1).lower()} absorber")
    return ()
