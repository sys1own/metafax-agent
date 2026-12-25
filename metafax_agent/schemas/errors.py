"""Typed domain exceptions. Each carries the exit code the CLI reports."""

from __future__ import annotations

from metafax_agent.schemas.exit_codes import MetafaxExitCode


class MetafaxError(Exception):
    exit_code = MetafaxExitCode.INCONCLUSIVE_OR_RUNTIME


class ConfigError(MetafaxError):
    exit_code = MetafaxExitCode.PREFLIGHT_REFUSED_OR_CLI


class PreflightRefusalError(MetafaxError):
    """Raised before any workspace or ledger row exists."""

    exit_code = MetafaxExitCode.PREFLIGHT_REFUSED_OR_CLI

    def __init__(self, code: str, reason: str) -> None:
        super().__init__(f"{code}: {reason}")
        self.code = code
        self.reason = reason


class SealingError(MetafaxError):
    """BLAKE3 seal, hash-chain or lockfile mismatch."""

    exit_code = MetafaxExitCode.FATAL_INTEGRITY_HALT


class ParityError(SealingError):
    """Rust runtime and Python oracle disagree beyond the parity threshold."""


class ToolchainError(MetafaxError):
    """Solver, subprocess or compiler fault."""

    exit_code = MetafaxExitCode.FATAL_TOOLCHAIN_HALT


class SandboxTimeoutError(ToolchainError):
    pass


class BudgetExhausted(MetafaxError):
    exit_code = MetafaxExitCode.BUDGET_EXHAUSTED


class ProviderError(MetafaxError):
    def __init__(self, code: str, message: str, hint: str = "") -> None:
        super().__init__(f"{code}: {message}")
        self.code, self.message, self.hint = code, message, hint
