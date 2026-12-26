"""Crash-resumable SQLite WAL store for the dual-frontier search state and the billing ledger."""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from typing import Any

from metafax_agent.storage.hash_chain import GENESIS_HASH, HashChainEntry, chain_hash, verify_entries
from metafax_agent.storage.sealing import SealTag, canonical_jcs_bytes, seal_bytes

SCHEMA_SQL = """
PRAGMA journal_mode = WAL;
PRAGMA synchronous = FULL;

CREATE TABLE IF NOT EXISTS run_metadata (
    key TEXT PRIMARY KEY, value_jcs TEXT NOT NULL, seal_hex TEXT NOT NULL, updated_at REAL NOT NULL);
CREATE TABLE IF NOT EXISTS dual_frontier_nodes (
    node_id TEXT PRIMARY KEY, direction TEXT NOT NULL, node_kind TEXT NOT NULL, family_id TEXT NOT NULL,
    status TEXT NOT NULL, payload_jcs TEXT NOT NULL, seal_hex TEXT NOT NULL, created_at REAL NOT NULL);
CREATE TABLE IF NOT EXISTS bridge_edges (
    edge_id TEXT PRIMARY KEY, forward_node_id TEXT NOT NULL, reverse_node_id TEXT NOT NULL, status TEXT NOT NULL,
    distance REAL NOT NULL, payload_jcs TEXT NOT NULL, seal_hex TEXT NOT NULL, created_at REAL NOT NULL);
CREATE TABLE IF NOT EXISTS mome_cvt_cells (
    cell_id INTEGER NOT NULL, node_id TEXT NOT NULL, payload_jcs TEXT NOT NULL, seal_hex TEXT NOT NULL,
    updated_at REAL NOT NULL, PRIMARY KEY (cell_id, node_id));
CREATE TABLE IF NOT EXISTS refutation_ledger (
    mep_digest TEXT PRIMARY KEY, cert_kind TEXT NOT NULL, causal_scope TEXT NOT NULL, family_id TEXT NOT NULL,
    policy TEXT NOT NULL, tag INTEGER NOT NULL, payload_jcs TEXT NOT NULL, seal_hex TEXT NOT NULL, created_at REAL NOT NULL);
CREATE TABLE IF NOT EXISTS epoch_state (
    key TEXT PRIMARY KEY, payload_jcs TEXT NOT NULL, seal_hex TEXT NOT NULL, updated_at REAL NOT NULL);
CREATE TABLE IF NOT EXISTS billing_hash_chain (
    seq INTEGER PRIMARY KEY, prev_hash TEXT NOT NULL, tag INTEGER NOT NULL, payload_jcs TEXT NOT NULL,
    entry_hash TEXT NOT NULL, created_at REAL NOT NULL);
CREATE TABLE IF NOT EXISTS llm_calls (
    call_key TEXT PRIMARY KEY, cycle INTEGER NOT NULL, stage TEXT NOT NULL, payload_jcs TEXT NOT NULL,
    seal_hex TEXT NOT NULL, created_at REAL NOT NULL);
CREATE TABLE IF NOT EXISTS run_checkpoints (
    cycle INTEGER PRIMARY KEY, mode TEXT NOT NULL, payload_jcs TEXT NOT NULL, seal_hex TEXT NOT NULL, created_at REAL NOT NULL);
CREATE TABLE IF NOT EXISTS run_journal (
    stream TEXT NOT NULL, seq INTEGER NOT NULL, payload_jcs TEXT NOT NULL, seal_hex TEXT NOT NULL, PRIMARY KEY (stream, seq));
"""

_SEALED_TABLES = {
    "run_metadata": ("key", SealTag.RUN_MANIFEST),
    "dual_frontier_nodes": ("node_id", SealTag.HYPOTHESIS_NODE),
    "bridge_edges": ("edge_id", SealTag.BRIDGE_EDGE),
    "mome_cvt_cells": ("node_id", SealTag.HYPOTHESIS_NODE),
    "epoch_state": ("key", SealTag.BLOCK_AB_PREFIX_LOCK),
    "llm_calls": ("call_key", SealTag.CYCLE_BRIEF),
    "run_checkpoints": ("cycle", SealTag.CHECKPOINT_STATE),
}


JOURNAL_STREAMS = ("cycle_log", "witnesses", "progress.receipts", "meta.history", "signatures")
"""Checkpoint lists that only ever grow. Each item is stored once; a checkpoint records how many it covers."""
UNORDERED_STREAMS = ("signatures",)


def _split(payload: dict[str, Any], stream: str) -> tuple[dict[str, Any], str]:
    """The (shallow-copied) dictionary holding one journaled list, and the list's key inside it."""
    *parents, key = stream.split(".")
    node = payload
    for name in parents:
        node[name] = dict(node.get(name) or {})
        node = node[name]
    return node, key


class StateDB:
    def __init__(self, db_path: str | Path, *, read_only: bool = False) -> None:
        self.db_path = Path(db_path)
        self.read_only = read_only
        if read_only:  # for live displays: never creates tables, never touches a sealed workspace
            self._conn = sqlite3.connect(f"{self.db_path.resolve().as_uri()}?mode=ro", uri=True, timeout=30.0)
            self._conn.row_factory = sqlite3.Row
            return
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(SCHEMA_SQL)
        self._conn.commit()

    def close(self) -> None:
        if not self.read_only:
            self._conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        self._conn.close()

    def __enter__(self) -> StateDB:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    @staticmethod
    def _sealed(tag: int, payload: Any) -> tuple[str, str]:
        jcs = canonical_jcs_bytes(payload)
        return jcs.decode("utf-8"), seal_bytes(tag, jcs)

    def _write(self, sql: str, args: tuple) -> None:
        self._conn.execute(sql, args)
        self._conn.commit()

    # metadata ---------------------------------------------------------------
    def set_metadata(self, key: str, value: Any) -> str:
        jcs, seal = self._sealed(SealTag.RUN_MANIFEST, value)
        self._write("INSERT OR REPLACE INTO run_metadata VALUES (?,?,?,?)", (key, jcs, seal, time.time()))
        return seal

    def get_metadata(self, key: str) -> Any:
        row = self._conn.execute("SELECT value_jcs FROM run_metadata WHERE key=?", (key,)).fetchone()
        return None if row is None else json.loads(row["value_jcs"])

    # graph ------------------------------------------------------------------
    def upsert_node(self, node_id: str, direction: str, node_kind: str, family_id: str, status: str, payload: Any) -> None:
        jcs, seal = self._sealed(SealTag.HYPOTHESIS_NODE, payload)
        self._write(
            "INSERT OR REPLACE INTO dual_frontier_nodes VALUES (?,?,?,?,?,?,?,?)",
            (node_id, direction, node_kind, family_id, status, jcs, seal, time.time()),
        )

    def upsert_edge(self, edge_id: str, forward: str, reverse: str, status: str, distance: float, payload: Any) -> None:
        jcs, seal = self._sealed(SealTag.BRIDGE_EDGE, payload)
        self._write(
            "INSERT OR REPLACE INTO bridge_edges VALUES (?,?,?,?,?,?,?,?)",
            (edge_id, forward, reverse, status, distance, jcs, seal, time.time()),
        )

    def upsert_cell(self, cell_id: int, node_id: str, payload: Any) -> None:
        jcs, seal = self._sealed(SealTag.HYPOTHESIS_NODE, payload)
        self._write("INSERT OR REPLACE INTO mome_cvt_cells VALUES (?,?,?,?,?)", (cell_id, node_id, jcs, seal, time.time()))

    def delete_cell_member(self, cell_id: int, node_id: str) -> None:
        self._write("DELETE FROM mome_cvt_cells WHERE cell_id=? AND node_id=?", (cell_id, node_id))

    def record_refutation(self, mep_digest: str, cert_kind: str, scope: str, family_id: str, tag: int, payload: Any) -> None:
        jcs, seal = self._sealed(tag, payload)
        self._write(
            "INSERT OR IGNORE INTO refutation_ledger VALUES (?,?,?,?,'NEGATIVE_CONSTRAINT_ONLY',?,?,?,?)",
            (mep_digest, cert_kind, scope, family_id, tag, jcs, seal, time.time()),
        )

    def list_refutations(self) -> list[dict[str, Any]]:
        rows = self._conn.execute("SELECT * FROM refutation_ledger ORDER BY created_at, mep_digest").fetchall()
        return [{**dict(r), "payload": json.loads(r["payload_jcs"])} for r in rows]

    def list_rows(self, table: str) -> list[dict[str, Any]]:
        if table not in _SEALED_TABLES:
            raise ValueError(f"unknown table {table}")
        rows = self._conn.execute(f"SELECT * FROM {table} ORDER BY rowid").fetchall()  # noqa: S608 - allow-listed
        out = []
        for r in rows:
            d = dict(r)
            jcs = d.get("payload_jcs", d.get("value_jcs"))
            d["payload"] = json.loads(jcs)
            out.append(d)
        return out

    # epoch / llm / checkpoints ---------------------------------------------
    def set_epoch_state(self, key: str, payload: Any) -> None:
        jcs, seal = self._sealed(SealTag.BLOCK_AB_PREFIX_LOCK, payload)
        self._write("INSERT OR REPLACE INTO epoch_state VALUES (?,?,?,?)", (key, jcs, seal, time.time()))

    def get_epoch_state(self, key: str) -> Any:
        row = self._conn.execute("SELECT payload_jcs FROM epoch_state WHERE key=?", (key,)).fetchone()
        return None if row is None else json.loads(row["payload_jcs"])

    def put_llm_call(self, call_key: str, cycle: int, stage: str, payload: Any) -> None:
        jcs, seal = self._sealed(SealTag.CYCLE_BRIEF, payload)
        self._write("INSERT OR REPLACE INTO llm_calls VALUES (?,?,?,?,?,?)", (call_key, cycle, stage, jcs, seal, time.time()))

    def get_llm_call(self, call_key: str) -> Any:
        row = self._conn.execute("SELECT payload_jcs FROM llm_calls WHERE call_key=?", (call_key,)).fetchone()
        return None if row is None else json.loads(row["payload_jcs"])

    def save_checkpoint(self, cycle: int, mode: str, payload: Any) -> None:
        """Store the state with its growing lists journaled, so checkpoint size does not grow with the run."""
        payload = dict(payload)
        before = self._latest_checkpoint_row()
        covered = json.loads(before["payload_jcs"]).get("journal", {}) if before else {}
        journal: dict[str, int] = {}
        with self._conn:
            for stream in JOURNAL_STREAMS:
                node, key = _split(payload, stream)
                if key not in node:
                    continue
                items = list(node.pop(key))
                start = min(int(covered.get(stream, 0)), len(items))
                if stream in UNORDERED_STREAMS:
                    start = int(covered.get(stream, 0))
                    kept = self._journal(stream, start)
                    items = kept + sorted(set(items) - set(kept))
                self._conn.execute("DELETE FROM run_journal WHERE stream=? AND seq>=?", (stream, start))
                for seq in range(start, len(items)):
                    jcs, seal = self._sealed(SealTag.CHECKPOINT_STATE, items[seq])
                    self._conn.execute("INSERT INTO run_journal VALUES (?,?,?,?)", (stream, seq, jcs, seal))
                journal[stream] = len(items)
            payload["journal"] = journal
            jcs, seal = self._sealed(SealTag.CHECKPOINT_STATE, payload)
            self._conn.execute("INSERT OR REPLACE INTO run_checkpoints VALUES (?,?,?,?,?)",
                               (cycle, mode, jcs, seal, time.time()))

    def _journal(self, stream: str, count: int) -> list[Any]:
        rows = self._conn.execute(
            "SELECT payload_jcs FROM run_journal WHERE stream=? AND seq<? ORDER BY seq", (stream, count)).fetchall()
        return [json.loads(r["payload_jcs"]) for r in rows]

    def _latest_checkpoint_row(self) -> sqlite3.Row | None:
        return self._conn.execute("SELECT * FROM run_checkpoints ORDER BY cycle DESC LIMIT 1").fetchone()

    def latest_checkpoint(self) -> dict[str, Any] | None:
        """The newest checkpoint with its journaled lists put back."""
        row = self._latest_checkpoint_row()
        if row is None:
            return None
        payload = json.loads(row["payload_jcs"])
        for stream, count in payload.pop("journal", {}).items():
            node, key = _split(payload, stream)
            items = self._journal(stream, int(count))
            node[key] = sorted(items) if stream in UNORDERED_STREAMS else items
        return {**dict(row), "payload": payload}

    # billing ----------------------------------------------------------------
    def append_billing(self, payload: dict[str, Any]) -> str:
        jcs = canonical_jcs_bytes(payload).decode("utf-8")
        tag = int(SealTag.BILLING_ENTRY)
        with self._conn:
            self._conn.execute("BEGIN IMMEDIATE")
            row = self._conn.execute("SELECT seq, entry_hash FROM billing_hash_chain ORDER BY seq DESC LIMIT 1").fetchone()
            seq = 0 if row is None else int(row["seq"]) + 1
            prev = GENESIS_HASH if row is None else str(row["entry_hash"])
            entry_hash = chain_hash(tag, seq, prev, jcs)
            self._conn.execute(
                "INSERT INTO billing_hash_chain VALUES (?,?,?,?,?,?)", (seq, prev, tag, jcs, entry_hash, time.time())
            )
        return entry_hash

    def billing_rows(self) -> list[dict[str, Any]]:
        rows = self._conn.execute("SELECT * FROM billing_hash_chain ORDER BY seq").fetchall()
        return [{**dict(r), "payload": json.loads(r["payload_jcs"])} for r in rows]

    def billing_total_usd(self) -> float:
        return round(sum(float(r["payload"]["amount_usd"]) for r in self.billing_rows() if r["payload"].get("settled")), 8)

    def billing_by_cycle(self) -> dict[int, float]:
        """Settled USD per cycle, derived from the ledger itself (stable across pause and resume)."""
        out: dict[int, float] = {}
        for r in self.billing_rows():
            p = r["payload"]
            if p.get("settled"):
                out[int(p["cycle"])] = round(out.get(int(p["cycle"]), 0.0) + float(p["amount_usd"]), 8)
        return out

    def billing_head(self) -> tuple[int, str]:
        rows = self.billing_rows()
        return len(rows), rows[-1]["entry_hash"] if rows else GENESIS_HASH

    # integrity --------------------------------------------------------------
    def verify_integrity(self) -> list[str]:
        """Re-derive every row seal and the billing chain. Returns human-readable failures."""
        failures: list[str] = []
        entries = [
            HashChainEntry(r["seq"], r["prev_hash"], r["tag"], r["payload_jcs"], r["entry_hash"]) for r in self.billing_rows()
        ]
        ok, why = verify_entries(entries)
        if not ok:
            failures.append(f"billing_hash_chain: {why}")
        for table, (key, tag) in _SEALED_TABLES.items():
            column = "value_jcs" if table == "run_metadata" else "payload_jcs"
            for r in self._conn.execute(f"SELECT {key} AS k, {column} AS j, seal_hex FROM {table}").fetchall():  # noqa: S608
                if seal_bytes(tag, r["j"].encode("utf-8")) != r["seal_hex"]:
                    failures.append(f"{table}[{r['k']}]: seal mismatch")
        failures += self._verify_journal()
        for r in self._conn.execute("SELECT mep_digest, tag, payload_jcs, seal_hex FROM refutation_ledger").fetchall():
            if seal_bytes(r["tag"], r["payload_jcs"].encode("utf-8")) != r["seal_hex"]:
                failures.append(f"refutation_ledger[{r['mep_digest'][:12]}]: seal mismatch")
        return failures

    def _verify_journal(self) -> list[str]:
        """Journal seals, and that no checkpoint covers more entries than are still there."""
        if not self._conn.execute("SELECT 1 FROM sqlite_master WHERE name='run_journal'").fetchone():
            return []
        failures = [
            f"run_journal[{r['stream']}:{r['seq']}]: seal mismatch"
            for r in self._conn.execute("SELECT stream, seq, payload_jcs, seal_hex FROM run_journal").fetchall()
            if seal_bytes(SealTag.CHECKPOINT_STATE, r["payload_jcs"].encode("utf-8")) != r["seal_hex"]]
        row = self._latest_checkpoint_row()
        for stream, count in (json.loads(row["payload_jcs"]).get("journal", {}) if row else {}).items():
            if len(self._journal(stream, int(count))) != int(count):
                failures.append(f"run_journal[{stream}]: entries are missing")
        return failures
