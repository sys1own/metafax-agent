"""Append-only BLAKE3 hash chain verification (billing and progress ledgers)."""

from __future__ import annotations

from dataclasses import dataclass

from metafax_agent.storage.sealing import seal_bytes

GENESIS_HASH = "0" * 64


@dataclass(frozen=True)
class HashChainEntry:
    seq: int
    prev_hash: str
    tag: int
    payload_jcs: str
    entry_hash: str


def chain_hash(tag: int, seq: int, prev_hash: str, payload_jcs: str) -> str:
    return seal_bytes(tag, f"{seq}|{prev_hash}|{payload_jcs}".encode("utf-8"))


def verify_entries(entries: list[HashChainEntry]) -> tuple[bool, str]:
    prev = GENESIS_HASH
    for idx, e in enumerate(entries):
        if e.seq != idx:
            return False, f"sequence mismatch at index {idx}: got {e.seq}"
        if e.prev_hash != prev:
            return False, f"broken prev_hash link at seq {idx}"
        if chain_hash(e.tag, e.seq, e.prev_hash, e.payload_jcs) != e.entry_hash:
            return False, f"BLAKE3 digest mismatch at seq {idx}"
        prev = e.entry_hash
    return True, "ok"
