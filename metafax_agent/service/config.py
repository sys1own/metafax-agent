"""What `metafax serve` was started with, and how providers are built from it."""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from metafax_agent.control.deepseek_provider import KEY_ENV_VAR, LazyDeepSeek, load_pricing
from metafax_agent.control.llm_two_stage import ScriptedProvider
from metafax_agent.schemas.errors import ConfigError

MAX_RUN_ENV_VAR = "METAFAX_WEB_MAX_RUN_USD"
DEFAULT_MAX_RUN_USD = 0.75
PROVIDERS = ("deepseek", "scripted")


def max_run_usd_from_env() -> float:
    raw = os.environ.get(MAX_RUN_ENV_VAR, "")
    if not raw:
        return DEFAULT_MAX_RUN_USD
    try:
        value = float(raw)
    except ValueError as exc:
        raise ConfigError(f"{MAX_RUN_ENV_VAR} must be a number") from exc
    if not 0 <= value <= 1000:
        raise ConfigError(f"{MAX_RUN_ENV_VAR} must be between 0 and 1000")
    return value


@dataclass
class ServerConfig:
    projects_dir: Path
    provider: str = "deepseek"
    pricing: str | None = None
    packs_dir: str | None = None
    max_run_usd: float = DEFAULT_MAX_RUN_USD
    transport: httpx.BaseTransport | None = None
    """Injection seam for offline tests."""
    api_key: str | None = None

    def __post_init__(self) -> None:
        if self.provider not in PROVIDERS:
            raise ConfigError(f"provider must be one of {PROVIDERS}")
        self.projects_dir = Path(self.projects_dir).resolve()
        if self.pricing:
            self.pricing = str(Path(self.pricing).resolve())
        if self.packs_dir:
            self.packs_dir = str(Path(self.packs_dir).resolve())

    @property
    def secret(self) -> str:
        return self.api_key or os.environ.get(KEY_ENV_VAR, "")

    def provider_factory(self, progress: Callable[[str], None],
                         should_cancel: Callable[[], bool] | None = None) -> Callable[..., Any]:
        if self.provider == "scripted":
            return lambda budget, packs: ScriptedProvider(packs, budget, load_pricing(self.pricing).models)
        return lambda budget, _packs: LazyDeepSeek(
            budget, self.pricing, progress=progress, transport=self.transport, api_key=self.api_key,
            should_cancel=should_cancel)

    def provider_status(self) -> dict[str, Any]:
        if self.provider == "scripted":
            return {"name": "scripted", "ready": True, "reason": "offline policy; costs are modeled, nothing is charged"}
        try:
            load_pricing(self.pricing)
        except ConfigError as exc:
            return {"name": "deepseek", "ready": False, "reason": str(exc)}
        if not self.secret:
            return {"name": "deepseek", "ready": False, "reason": f"{KEY_ENV_VAR} is not set"}
        return {"name": "deepseek", "ready": True, "reason": ""}
