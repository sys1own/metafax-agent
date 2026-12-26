"""Phrase-level reading of an English directive: spelled-out units, material roles and process ceilings.

Used by parser version 2. Version 1 never calls it, so a workspace sealed under version 1 re-reads identically at audit.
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


_PART_LIMIT = (rf"(?:polymer|polyimide|layer|substrate)\b[^.;\d]{{0,30}}?(?:must not|may not|cannot|can not|should not)"
               rf" exceed {_NUM} ?K\b")


def process_ceiling(text: str, part_limits: bool = False) -> float | None:
    """The tightest process temperature ceiling the directive states, or None.

    `part_limits` (parser version 3) also reads a limit stated on a part the process must not overheat.
    """
    found = []
    for pattern in (*_CEILINGS, _PART_LIMIT) if part_limits else _CEILINGS:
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


def tolerance(text: str, lengths: bool = False) -> tuple[float, str] | None:
    """(value, 'nm' or '%') of a fabrication tolerance, with or without a ± sign.

    `lengths` (parser version 3) also reads um and mm, converted to nm.
    """
    unit = r"(nm|um|mm|%)" if lengths else r"(nm|%)"
    for pattern in (
        rf"(?:±|\+/-) ?{_NUM} ?{unit}",
        rf"{_NUM} ?{unit}[- ](?:(?:per[- ]layer|thickness|fabrication|manufacturing|layer)[- ]){{0,2}}tolerance",
        rf"tolerances? (?:(?:of|=|is|at|within) ){{1,2}}{_NUM} ?{unit}",
    ):
        if m := re.search(pattern, text, re.I):
            value, stated = float(m.group(1)), m.group(2).lower()
            if stated in _NM_PER:
                return value * _NM_PER[stated], "nm"
            return value, stated
    return None


# ------------------------------------------------------------------------------------------------ total thickness
_NM_PER = {"nm": 1.0, "um": 1e3, "mm": 1e6, "cm": 1e7}
_LEN = r"(nm|um|mm|cm)\b"
_UPPER = (r"(?:≤|<=|<|at most|no more than|not more than|no greater than|below|under|up to|not (?:to )?exceed(?:ing)?|"
          r"of at most|capped at|limited to|less than|thinner than)")
_PART = r"(?!per[- ]layer|layer)"
_THICKNESS_CAPS = (
    rf"(?:total|overall) (?:{_PART}[\w-]+ )?thickness(?: cap| limit| budget| ceiling)?"
    rf"(?: (?:is|must be|must stay|should be|be|remains?|stays?))?(?: of| =)?(?: {_UPPER})? ?{_NUM} ?{_LEN}",
    rf"(?<!layer )thickness(?: (?:is|must be|must stay|should be))? ?{_UPPER} ?{_NUM} ?{_LEN}",
    rf"(?:maximum|max\.?) (?:total |overall )?thickness(?: of| =| is)? ?{_NUM} ?{_LEN}",
    rf"thickness (?:cap|limit|budget|ceiling)(?: of| =| is)?(?: {_UPPER})? ?{_NUM} ?{_LEN}",
    rf"{_UPPER} ?{_NUM} ?{_LEN} (?:(?:total|overall) )?(?:thick\b|in (?:total |overall )?thickness)",
    rf"thinner than ?{_NUM} ?{_LEN}",
    rf"{_NUM} ?{_LEN} (?:total |overall )?thickness (?:cap|limit|budget|ceiling|maximum)",
)


def total_thickness_cap_mm(text: str) -> float | None:
    """The tightest total stack thickness the directive allows, in mm, or None."""
    found = []
    for pattern in _THICKNESS_CAPS:
        for m in re.finditer(pattern, text, re.I):
            if re.search(r"(?:per[- ]layer|each layer|layer) (?:\w+ )?$", text[:m.start()], re.I):
                continue
            found.append(float(m.group(1)) * _NM_PER[m.group(2).lower()] * 1e-6)
    return min(found, default=None)


# ------------------------------------------------------------------------------------------------ incidence
def incidence(text: str) -> float | None:
    """The stated angle of incidence in degrees; None when the directive states none."""
    angle = rf"{_NUM} ?(?:°|deg\b)"
    for pattern in (
        rf"{angle}(?: angle of)?[- ]incidence",
        rf"{angle}[- ]?off[- ]normal",
        rf"(?:angle of incidence|incidence(?: angle)?)(?: of| =| is| at)? ?{angle}",
        rf"incident at (?:an angle of )?{angle}",
    ):
        if m := re.search(pattern, text, re.I):
            return float(m.group(1))
    return None


def states_oblique_incidence(text: str) -> bool:
    return bool(re.search(r"\b(?:oblique|grazing|non[- ]?normal|off[- ]normal|wide[- ]angle|omnidirectional)\b"
                          r"(?!(?:[- ]\w+)? strut)", text, re.I))


# ------------------------------------------------------------------------------------------------ unread constraints
_AMOUNT = r"(\d+(?:\.\d+)?)"
_QUANTITY_UNIT = (r"(?:nm|um|mm|cm|m|K|GPa|MPa|kPa|kHz|MHz|Hz|%|deg|W/mK|W/\(m[ .*·]?K\)|pairs?|layers?|periods?|"
                  r"bilayers?|steps?)(?![A-Za-z0-9])")
_LIMITER = (r"(?:≤|≥|<=|>=|=<|=>|<|>|at most|at least|no more than|not more than|no less than|not less than|"
            r"no greater than|less than|more than|greater than|below|above|under|over|up to|within|"
            r"maximum(?: of)?|minimum(?: of)?|max\.?(?: of)?|min\.?(?: of)?|not (?:to )?exceed(?:ing)?|exceed(?:ing|s)?|"
            r"capped at|limited to|thinner than|thicker than)")
_BOUND_NOUN = r"(?:thickness|tolerance|ceiling|cap|limit|budget|maximum|minimum)"
_CONSTRAINTS = (
    rf"{_LIMITER} ?(?:a |an )?{_AMOUNT} ?[- ]?{_QUANTITY_UNIT}",
    rf"(?:±|\+/-) ?{_AMOUNT}(?: ?{_QUANTITY_UNIT})?",
    rf"{_BOUND_NOUN}(?: (?:of|is|at|=))? ?{_AMOUNT} ?{_QUANTITY_UNIT}",
    rf"{_AMOUNT} ?{_QUANTITY_UNIT}[- ](?:(?:total|overall|thermal|process) )?{_BOUND_NOUN}",
    rf"{_AMOUNT} ?{_QUANTITY_UNIT} (?:or (?:less|more|below|above)|at most|at least|max\b|min\b)",
    rf"(?:≤|≥|<=|>=) ?{_AMOUNT}",
)


def constraint_phrases(text: str) -> list[tuple[str, tuple[int, int]]]:
    """(phrase, span of its number) for every quantitative limit the directive appears to state."""
    out: dict[tuple[int, int], str] = {}
    for pattern in _CONSTRAINTS:
        for m in re.finditer(pattern, text, re.I):
            span = m.span(1)
            if span not in out or len(m.group(0)) > len(out[span]):
                out[span] = m.group(0).strip()
    return [(phrase, span) for span, phrase in sorted(out.items())]
