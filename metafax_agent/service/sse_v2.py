"""SSE v2.0 broker: per-run monotonic ids, Last-Event-ID replay, 15 s heartbeats, one terminal event.

Events are kept in the server's own SQLite database (never in a workspace), so a reloaded page or a restarted
server replays the same ids and the browser can drop duplicates by run_id and id.
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
import threading
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SSE_HEADERS = {
    "Content-Type": "text/event-stream; charset=utf-8",
    "Cache-Control": "no-cache, no-transform",
    "Connection": "keep-alive",
    "X-Accel-Buffering": "no",
}


@dataclass(frozen=True)
class SSEEvent:
    run_id: str
    event_id: int
    event_type: str
    data: dict[str, Any]
    terminal: bool = False

    def format_wire(self) -> str:
        payload = json.dumps({"run_id": self.run_id, **self.data}, separators=(",", ":"), allow_nan=False)
        return f"id: {self.event_id}\nevent: {self.event_type}\ndata: {payload}\n\n"


class EventBroker:
    def __init__(self, db_path: str | Path) -> None:
        self._lock = threading.RLock()
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(db_path), timeout=30.0, check_same_thread=False)
        with self._conn:
            self._conn.execute("PRAGMA journal_mode = WAL")
            self._conn.execute(
                "CREATE TABLE IF NOT EXISTS events (run_id TEXT NOT NULL, id INTEGER NOT NULL, type TEXT NOT NULL, "
                "data TEXT NOT NULL, terminal INTEGER NOT NULL, PRIMARY KEY (run_id, id))")

    def open_run(self, run_id: str) -> None:
        self.publish(run_id, "state", {"status": "QUEUED"})

    def publish(self, run_id: str, event_type: str, data: dict[str, Any], terminal: bool = False) -> SSEEvent | None:
        with self._lock:
            if self.is_terminal(run_id):
                return None
            with self._conn:
                last = self._conn.execute("SELECT COALESCE(MAX(id), 0) FROM events WHERE run_id=?", (run_id,)).fetchone()[0]
                self._conn.execute("INSERT INTO events VALUES (?,?,?,?,?)",
                                   (run_id, last + 1, event_type, json.dumps(data), int(terminal)))
            return SSEEvent(run_id, last + 1, event_type, data, terminal)

    def replay_since(self, run_id: str, last_event_id: int = 0) -> list[SSEEvent]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, type, data, terminal FROM events WHERE run_id=? AND id>? ORDER BY id",
                (run_id, last_event_id)).fetchall()
        return [SSEEvent(run_id, r[0], r[1], json.loads(r[2]), bool(r[3])) for r in rows]

    def has_run(self, run_id: str) -> bool:
        with self._lock:
            return self._conn.execute("SELECT 1 FROM events WHERE run_id=? LIMIT 1", (run_id,)).fetchone() is not None

    def is_terminal(self, run_id: str) -> bool:
        with self._lock:
            return self._conn.execute("SELECT 1 FROM events WHERE run_id=? AND terminal=1", (run_id,)).fetchone() is not None

    async def stream(
        self, run_id: str, last_event_id: int = 0, *, heartbeat_secs: float = 15.0, poll_secs: float = 0.2,
        is_alive: Callable[[], bool] | None = None,
    ) -> AsyncIterator[str]:
        """Yield events after `last_event_id`. A run with no terminal event and no worker is closed as failed."""
        cursor, idle, dead = last_event_id, 0.0, 0
        yield "retry: 1500\n\n"
        while True:
            events = self.replay_since(run_id, cursor)
            for event in events:
                cursor, idle = event.event_id, 0.0
                yield event.format_wire()
                if event.terminal:
                    return
            if not events:
                if self.is_terminal(run_id):
                    return
                dead = dead + 1 if is_alive is not None and not is_alive() else 0
                if dead >= 5:  # several polls in a row: not a start or finish race
                    self.publish(run_id, "run_failed", {
                        "code": "RUN_INTERRUPTED", "detail": "the worker is gone; resume continues from the last checkpoint"},
                        terminal=True)
                    continue
            await asyncio.sleep(poll_secs)
            idle += poll_secs
            if idle >= heartbeat_secs:
                idle = 0.0
                yield ": keepalive\n\n"
