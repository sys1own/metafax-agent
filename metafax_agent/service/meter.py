"""Spend outside a run (planner, spec commentary), held and settled in the server's own ledger.

It is never written into a workspace: a workspace's billing chain is sealed by its run manifest.
"""

from __future__ import annotations

import threading

from metafax_agent.control.deepseek_provider import DeepSeekProvider
from metafax_agent.governance.budget_governor import BudgetGovernor
from metafax_agent.schemas.errors import MetafaxError
from metafax_agent.service.config import ServerConfig
from metafax_agent.service.errors import ServiceError
from metafax_agent.storage.state_db import StateDB

PER_CALL_CAP_USD = 0.05


class SideMeter:
    def __init__(self, config: ServerConfig) -> None:
        self.config = config
        self.path = config.projects_dir / ".server" / "side_spend.db"
        self._lock = threading.Lock()

    def total_usd(self) -> float:
        with self._lock, StateDB(self.path) as db:
            return db.billing_total_usd()

    def ask(self, system: str, user: str, *, label: str, max_tokens: int) -> tuple[str, float, str]:
        """(content, settled USD, model) for one capped JSON call."""
        with self._lock, StateDB(self.path) as db:
            before = db.billing_total_usd()
            cap = before + min(PER_CALL_CAP_USD, self.config.max_run_usd)
            budget = BudgetGovernor(db, cap, reserve_fraction=0.0)
            try:
                provider = DeepSeekProvider(budget, pricing_path=self.config.pricing, api_key=self.config.api_key,
                                            transport=self.config.transport)
                content, usage = provider.complete(system, user, label=label, max_tokens=max_tokens)
            except MetafaxError as exc:
                detail = str(exc)
                if self.config.secret:
                    detail = detail.replace(self.config.secret, "[REDACTED]")
                raise ServiceError(502, getattr(exc, "code", "PROVIDER_UNAVAILABLE"), detail[:300]) from exc
            return content, round(db.billing_total_usd() - before, 8), usage.model
