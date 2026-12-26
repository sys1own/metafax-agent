"""Locate or build the pure-std Rust kernel and speak its line protocol.

Order: METAFAX_SIM_RUNTIME_BIN (strict) -> build the packaged sources into a cache keyed by their BLAKE3
digest -> an existing build (only when cargo is unavailable).
"""

from __future__ import annotations

import functools
import importlib.resources
import os
import shutil
import subprocess
import time
from pathlib import Path

import blake3

from metafax_agent.schemas import heartbeat
from metafax_agent.schemas.errors import ToolchainError
from metafax_agent.sim.tmm_affine import CertResult, Stack

BINARY = "metafax_sim_cli"
SOURCES = (
    "Cargo.toml",
    "src/lib.rs",
    "src/cplx.rs",
    "src/enclosure.rs",
    "src/smatrix.rs",
    "src/closures.rs",
    "src/nsga.rs",
    "src/bin/metafax_sim_cli.rs",
)


def source_dir() -> Path:
    return Path(str(importlib.resources.files("metafax_agent").joinpath("sim/rust_runtime")))


def source_digest() -> str:
    h = blake3.blake3()
    for rel in SOURCES:
        h.update(rel.encode() + b"\0" + (source_dir() / rel).read_bytes() + b"\0")
    return h.hexdigest()


def cache_root() -> Path:
    return Path(os.environ.get("METAFAX_CACHE_DIR") or Path.home() / ".cache" / "metafax_agent")


def _build(dest: Path) -> Path:
    work = dest / "build"
    for rel in SOURCES:
        target = work / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((source_dir() / rel).read_bytes())
    # make the copy its own workspace so no parent Cargo.toml can capture it
    with (work / "Cargo.toml").open("a", encoding="utf-8") as fh:
        fh.write("\n[workspace]\n")
    proc = subprocess.run(
        ["cargo", "build", "--release", "--offline", "--target-dir", str(dest / "target")],
        cwd=work, capture_output=True, text=True, timeout=600, check=False,
    )
    if proc.returncode != 0:
        raise ToolchainError(f"cargo build of the native kernel failed:\n{proc.stderr[-2000:]}")
    tmp = dest / f".{BINARY}.{os.getpid()}"
    shutil.copy2(dest / "target" / "release" / BINARY, tmp)
    exe = dest / BINARY
    os.replace(tmp, exe)
    return exe


@functools.lru_cache(maxsize=4)
def _locate(env_bin: str | None, cache: str) -> Path:
    if env_bin:
        if not os.access(env_bin, os.X_OK):
            raise ToolchainError(f"METAFAX_SIM_RUNTIME_BIN={env_bin} is not an executable")
        return Path(env_bin)
    dest = Path(cache) / f"native-{source_digest()[:16]}"
    if os.access(dest / BINARY, os.X_OK):
        return dest / BINARY
    if shutil.which("cargo"):
        dest.mkdir(parents=True, exist_ok=True)
        return _build(dest)
    found = shutil.which(BINARY)
    if found:
        return Path(found)
    raise ToolchainError("no cargo toolchain and no prebuilt metafax_sim_cli on PATH")


def binary_path() -> Path:
    return _locate(os.environ.get("METAFAX_SIM_RUNTIME_BIN"), str(cache_root()))


def _communicate(text: str, timeout_s: float) -> tuple[int, str, str]:
    """One kernel process, with a heartbeat while a long batch is still running."""
    deadline = time.monotonic() + timeout_s
    with subprocess.Popen(
            [str(binary_path())], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) as proc:
        payload: str | None = text
        while True:
            try:
                stdout, stderr = proc.communicate(payload, timeout=heartbeat.INTERVAL_SECS)
                return proc.returncode, stdout, stderr
            except subprocess.TimeoutExpired as exc:
                payload = None  # already being written; communicate must not be handed it again
                if time.monotonic() > deadline:
                    proc.kill()
                    raise ToolchainError(f"native kernel exceeded {timeout_s}s") from exc
                heartbeat.beat()


def run(requests: list[str], timeout_s: float = 600.0) -> list[str]:
    if not requests:
        return []
    heartbeat.beat()
    returncode, stdout, stderr = _communicate("\n".join(requests) + "\n", timeout_s)
    lines = stdout.splitlines()
    if returncode != 0 or len(lines) != len(requests):
        raise ToolchainError(f"native kernel failed (rc={returncode}): {stderr[-500:]}")
    bad = next((ln for ln in lines if ln.startswith("ERR ")), None)
    if bad:
        raise ToolchainError(f"native kernel rejected a request: {bad}")
    return lines


def nominal(st: Stack, nus: list[float]) -> list[tuple[float, float]]:
    head = st.encode()
    out = []
    for line in run([f"NOM {head} {nu!r}" for nu in nus]):
        r, t = line.split()
        out.append((float(r), float(t)))
    return out


def parse_bounds(line: str) -> tuple[tuple[float, float], tuple[float, float], list[float]] | None:
    if line == "STRADDLE":
        return None
    v = [float(x) for x in line.split()]
    return (v[0], v[1]), (v[2], v[3]), v[4:]


def cert_request(
    st: Stack, nu_lo: float, nu_hi: float, nsub: int, prop: str, at_least: bool, threshold: float, max_depth: int = 2
) -> str:
    cmp = ">=" if at_least else "<="
    return f"CERT {st.encode()} {nu_lo!r} {nu_hi!r} {nsub} {prop} {cmp} {threshold!r} {max_depth}"


def parse_cert(line: str, n_layers: int) -> CertResult:
    status, *rest = line.split()
    v = [float(x) for x in rest]
    return CertResult(
        status, v[0], v[1], int(v[2]), int(v[3]), v[4], v[5], tuple(v[6 : 6 + n_layers]), tuple(v[6 + n_layers :])
    )


def certify(
    st: Stack, nu_lo: float, nu_hi: float, nsub: int, prop: str, at_least: bool, threshold: float, max_depth: int = 2
) -> CertResult:
    return parse_cert(run([cert_request(st, nu_lo, nu_hi, nsub, prop, at_least, threshold, max_depth)])[0], len(st.layers))
