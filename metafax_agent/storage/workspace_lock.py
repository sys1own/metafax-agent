"""One writer per workspace.

The budget ledger reconciles open holds when it is opened, so two processes on one workspace would book each
other's in-flight calls twice. The lock is advisory, held on a file inside the workspace, and released by the
operating system if the process dies.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

LOCK_NAME = ".metafax.lock"


class WorkspaceBusy(RuntimeError):
    pass


@contextmanager
def workspace_lock(root: str | Path) -> Iterator[None]:
    path = Path(root) / LOCK_NAME
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o644)
    try:
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise WorkspaceBusy(f"another process is running in {Path(root).name}") from exc
        yield
    finally:
        os.close(fd)
