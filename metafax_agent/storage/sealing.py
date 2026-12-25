"""Domain-separated BLAKE3 sealing and RFC 8785 (JCS) canonicalization.

Every sealed object is BLAKE3(tag_byte || JCS(object)). Tags are collision free; the ranges of the
upstream sealing scheme (0x01-0x07, 0x10-0x18, 0x24-0x26, 0x30-0x34, 0x40-0x49) keep their meaning and Metafax adds
0x50-0x56 (refutation certificates) and 0x60-0x65 (search-engine contracts).
"""

from __future__ import annotations

import json
import math
from enum import IntEnum
from typing import Any

import blake3


class SealTag(IntEnum):
    METAIR = 0x01
    SYSTEM_IR = 0x02
    VERIFICATION_RECEIPT = 0x03
    SIMULATION_RESULT = 0x04
    PARITY_REPORT = 0x05
    CHECKPOINT_STATE = 0x06
    INIT_LOCK = 0x07

    RUN_MANIFEST = 0x10
    BILLING_ENTRY = 0x11
    PROGRESS_LOG_ENTRY = 0x12
    PROBLEM_MAP = 0x13
    HYPOTHESIS_NODE = 0x14
    CYCLE_BRIEF = 0x15
    SYNTHESIS_DOSSIER = 0x16
    EXPORT_RESERVED = 0x17
    STANDALONE_SIM = 0x18

    DATA_PACK_LOCK = 0x24
    ARB_BALL_RECEIPT = 0x25
    UNSUPPORTED_MATH_WITNESS = 0x26

    SIM_ARCHIVE_MANIFEST = 0x30
    SIM_ARCHIVE_ARTIFACT = 0x31
    SIM_PARITY_RECEIPT = 0x32
    SIM_BUILD_JOB = 0x33
    SIM_EXPORT_BUNDLE = 0x34

    HYBRID_CONTRACT = 0x40
    HYBRID_SYSTEM_IR = 0x41
    HYBRID_PARITY_RECEIPT = 0x42
    HYBRID_DOSSIER = 0x43
    HYBRID_CERT_INTERFACE = 0x44
    HYBRID_SIM_RESULT = 0x45
    HYBRID_ROOT_ENCLOSURE = 0x49

    CERT_THERMAL_BUDGET_IIS = 0x50
    CERT_CHEMICAL_INCOMPATIBILITY = 0x51
    CERT_FEATURE_ENVELOPE = 0x52
    CERT_PHYSICAL_BOUND = 0x53
    CERT_REGIME_VALIDITY = 0x54
    CERT_TOLERANCE_COLLAPSE = 0x55
    CERT_MULTI_ROOT = 0x56

    MATERIAL_PROCESS_STATE = 0x60
    FRONTIER_GAP_WITNESS = 0x61
    BLOCK_AB_PREFIX_LOCK = 0x62
    PROGRESS_RECEIPT = 0x63
    PROCESS_OPERATOR_SPEC = 0x64
    BRIDGE_EDGE = 0x65


def _es_number(x: float) -> str:
    """ECMAScript Number.prototype.toString, as RFC 8785 section 3.2.2.3 requires."""
    if not math.isfinite(x):
        raise ValueError("JCS cannot encode NaN or Infinity")
    if x == 0:
        return "0"
    sign = "-" if x < 0 else ""
    mantissa, _, exp = repr(abs(x)).partition("e")
    int_part, _, frac = mantissa.partition(".")
    digits = (int_part + frac).lstrip("0")
    point = len(int_part) + int(exp or 0) - (len(int_part + frac) - len((int_part + frac).lstrip("0")))
    digits = digits.rstrip("0") or "0"
    k, n = len(digits), point
    if k <= n <= 21:
        return sign + digits + "0" * (n - k)
    if 0 < n <= 21:
        return sign + digits[:n] + "." + digits[n:]
    if -6 < n <= 0:
        return sign + "0." + "0" * (-n) + digits
    e = n - 1
    body = digits[0] + ("." + digits[1:] if k > 1 else "")
    return f"{sign}{body}e{'+' if e >= 0 else '-'}{abs(e)}"


def _jcs(obj: Any, out: list[str]) -> None:
    if hasattr(obj, "model_dump"):
        obj = obj.model_dump(mode="json")
    if obj is None:
        out.append("null")
    elif obj is True:
        out.append("true")
    elif obj is False:
        out.append("false")
    elif isinstance(obj, str):
        out.append(json.dumps(obj, ensure_ascii=False))
    elif isinstance(obj, int):
        out.append(str(int(obj)))
    elif isinstance(obj, float):
        out.append(_es_number(obj))
    elif isinstance(obj, dict):
        out.append("{")
        for i, (k, v) in enumerate(sorted(obj.items(), key=lambda kv: str(kv[0]).encode("utf-16-be"))):
            if i:
                out.append(",")
            out.append(json.dumps(str(k), ensure_ascii=False))
            out.append(":")
            _jcs(v, out)
        out.append("}")
    elif isinstance(obj, (list, tuple)):
        out.append("[")
        for i, v in enumerate(obj):
            if i:
                out.append(",")
            _jcs(v, out)
        out.append("]")
    elif isinstance(obj, (set, frozenset)):
        _jcs(sorted(obj), out)
    else:
        raise TypeError(f"JCS cannot encode {type(obj).__name__}")


def canonical_jcs_bytes(obj: Any) -> bytes:
    out: list[str] = []
    _jcs(obj, out)
    return "".join(out).encode("utf-8")


def seal_bytes(tag: SealTag | int, payload: bytes) -> str:
    t = int(tag)
    if not 0 <= t <= 255:
        raise ValueError(f"Invalid seal tag: {t}")
    h = blake3.blake3()
    h.update(bytes([t]))
    h.update(payload)
    return h.hexdigest()


def seal_jcs(tag: SealTag | int, obj: Any) -> str:
    return seal_bytes(tag, canonical_jcs_bytes(obj))


def verify_seal(tag: SealTag | int, payload: bytes, expected_hex: str) -> bool:
    return seal_bytes(tag, payload) == expected_hex.lower()
