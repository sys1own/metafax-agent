"""Liveness notices for long deterministic work: who is listening, what is running, and a throttled tick.

Verification and lever screening call `beat` from their hot paths. With nobody listening it does nothing, so the
numerical code stays free of any display concern.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

INTERVAL_SECS = 1.0


@dataclass
class _Listener:
    sink: Callable[[str], None]
    stage: str = ""
    last: float = 0.0
    checks: int = 0


_LISTENER: ContextVar[_Listener | None] = ContextVar("metafax_heartbeat", default=None)


@contextmanager
def listening(sink: Callable[[str], None]) -> Iterator[None]:
    token = _LISTENER.set(_Listener(sink, last=time.monotonic()))
    try:
        yield
    finally:
        _LISTENER.reset(token)


def stage(name: str, *, announce: bool = False) -> None:
    """Name the work now under way; `announce` reports it at once."""
    if (at := _LISTENER.get()) is None:
        return
    at.stage, at.checks = name, 0
    if announce:
        at.last = time.monotonic()
        at.sink(name)


def beat() -> None:
    """One unit of work done; reports at most once per interval."""
    if (at := _LISTENER.get()) is None:
        return
    at.checks += 1
    now = time.monotonic()
    if now - at.last >= INTERVAL_SECS:
        at.last = now
        at.sink(f"{at.stage or 'working'}: still checking ({at.checks} solver batches)")
