"""Metered DeepSeek client: Stage A reasoning prose, Stage B constrained JSON, every call held and settled.

Carried over from the sister verification agent. Both stages are reserved atomically at worst case before the first request.
Only the final `content` of a completion is ever used; `reasoning_content` is never substituted, and a call
that ends with finish_reason=length is rejected after its real spend is booked. Completed calls are memoized
in the workspace ledger so a resumed run never buys the same completion twice.
"""

from __future__ import annotations

import importlib.resources
import json
import math
import os
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from metafax_agent.control.llm_two_stage import CallUsage, ProbeRequest, ProbeResponse
from metafax_agent.governance.budget_governor import ROLE_SEARCH, BudgetGovernor
from metafax_agent.schemas.errors import BudgetExhausted, ConfigError, ProviderError
from metafax_agent.storage.sealing import SealTag, seal_jcs

PRICING_ENV_VAR = "METAFAX_PRICING_FILE"
KEY_ENV_VAR = "DEEPSEEK_API_KEY"
STAGE_A_MAX_TOKENS = 8000
STAGE_A_RETRY_MAX_TOKENS = 16000
STAGE_A_SAFE_FLOOR = 5000
"""Never buy a reasoning call with less room than this: smaller ones are mostly truncated and wasted."""
STAGE_A_HEADROOM = 1.1
STAGE_A_TRUNCATED_HEADROOM = 1.25
STAGE_A_OBSERVED = 8
STAGE_A_EFFORT = "low"
STAGE_B_MAX_TOKENS = 800
STAGE_B_RETRY_MAX_TOKENS = 1600
REPAIR_MAX_TOKENS = 256
RETRYABLE = ("PROVIDER_TRUNCATED", "PROVIDER_EMPTY_OUTPUT")
IDLE_READ_TIMEOUT_SECS = 90.0
CONNECT_TIMEOUT_SECS = 20.0
CALL_WALL_TIMEOUT_SECS = 600.0
TRANSIENT_RETRIES = 2


@dataclass(frozen=True)
class ModelPricing:
    input_usd_per_mtok: float
    cached_input_usd_per_mtok: float
    output_usd_per_mtok: float

    def compute_usd(self, prompt_tokens: int, cached_tokens: int, completion_tokens: int) -> float:
        uncached = max(0, prompt_tokens - cached_tokens)
        return (uncached * self.input_usd_per_mtok + cached_tokens * self.cached_input_usd_per_mtok
                + completion_tokens * self.output_usd_per_mtok) / 1e6


@dataclass(frozen=True)
class PricingTable:
    base_url: str
    models: dict[str, ModelPricing]
    config: dict[str, dict[str, Any]]
    roles: dict[str, str]


def default_pricing_path() -> Path:
    env = os.environ.get(PRICING_ENV_VAR)
    return Path(env) if env else Path(str(importlib.resources.files("metafax_agent").joinpath("pricing.json")))


def load_pricing(path: str | Path | None = None) -> PricingTable:
    source = Path(path) if path else default_pricing_path()
    try:
        ds = json.loads(source.read_text(encoding="utf-8"))["providers"]["deepseek"]
        models = {
            name: ModelPricing(float(c["input_usd_per_mtok"]), float(c["cached_input_usd_per_mtok"]),
                               float(c["output_usd_per_mtok"]))
            for name, c in ds["models"].items()
        }
        roles = {c["role"]: name for name, c in ds["models"].items() if "role" in c}
        if not {"fast", "reasoning"} <= set(roles):
            raise KeyError("roles 'fast' and 'reasoning'")
    except (OSError, ValueError, KeyError) as exc:
        raise ConfigError(f"pricing file {source} is unusable: {exc}") from exc
    return PricingTable(str(ds["base_url"]).rstrip("/"), models, dict(ds["models"]), roles)


def estimate_prompt_tokens(messages: list[dict[str, str]]) -> int:
    """Worst-case prompt estimate for holds: one token per three characters, all uncached."""
    return math.ceil(sum(len(m["content"]) for m in messages) / 3) + 16


class _Transient(Exception):
    pass


@dataclass(frozen=True)
class _SideCall:
    cycle: int
    role: str


@dataclass(frozen=True)
class _Completion:
    content: str
    finish: str
    usage: dict[str, Any]


class DeepSeekProvider:
    name = "deepseek"

    def __init__(
        self, budget: BudgetGovernor, pricing_path: str | Path | None = None, api_key: str | None = None,
        progress: Callable[[str], None] | None = None, transport: httpx.BaseTransport | None = None,
        should_cancel: Callable[[], bool] | None = None,
    ) -> None:
        self.api_key = api_key or os.environ.get(KEY_ENV_VAR, "")
        if not self.api_key:
            raise ConfigError(f"{KEY_ENV_VAR} is not set; no placeholder output is ever substituted")
        self.pricing = load_pricing(pricing_path)
        self.budget = budget
        self._progress = progress or (lambda _msg: None)
        self._transport = transport
        self._should_cancel = should_cancel
        self._dropped_params: set[str] = set()

    # ------------------------------------------------------------------ transport
    def _body(self, model: str, messages: list[dict[str, str]], max_tokens: int, json_mode: bool) -> dict[str, Any]:
        body: dict[str, Any] = {"model": model, "messages": messages, "max_tokens": max_tokens, "stream": True,
                                "stream_options": {"include_usage": True}}
        cfg = self.pricing.config.get(model, {})
        if json_mode:
            body["response_format"] = {"type": "json_object"}
            body["temperature"] = 0.0
            if cfg.get("supports_thinking_control") and "thinking" not in self._dropped_params:
                body["thinking"] = {"type": "disabled"}
        elif cfg.get("supports_reasoning_effort") and "reasoning_effort" not in self._dropped_params:
            body["reasoning_effort"] = STAGE_A_EFFORT
        return body

    def _stream(self, body: dict[str, Any]) -> _Completion:
        if self._should_cancel and self._should_cancel():
            return _Completion("", "cancelled", {"prompt_tokens": 0, "completion_tokens": 0})
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json",
                   "Accept": "text/event-stream"}
        timeout = httpx.Timeout(connect=CONNECT_TIMEOUT_SECS, read=IDLE_READ_TIMEOUT_SECS, write=30.0,
                                pool=CONNECT_TIMEOUT_SECS)
        content: list[str] = []
        produced = 0
        finish: str | None = None
        usage: dict[str, Any] | None = None
        accepted = False
        cancelled = False
        start = time.monotonic()
        try:
            with httpx.Client(timeout=timeout, transport=self._transport) as client, client.stream(
                    "POST", f"{self.pricing.base_url}/chat/completions", headers=headers, json=body) as response:
                if response.status_code != 200:
                    response.read()
                    self._raise_status(response.status_code, response.text, body)
                accepted = True
                for line in response.iter_lines():
                    if self._should_cancel and self._should_cancel():
                        cancelled = True
                        break
                    if time.monotonic() - start > CALL_WALL_TIMEOUT_SECS:
                        break
                    if not line.startswith("data:"):
                        continue
                    payload = line[5:].strip()
                    if payload == "[DONE]":
                        break
                    try:
                        chunk = json.loads(payload)
                    except ValueError:
                        continue
                    usage = chunk.get("usage") or usage
                    for choice in chunk.get("choices") or []:
                        delta = choice.get("delta") or {}
                        produced += len(delta.get("reasoning_content") or "")
                        if piece := delta.get("content"):
                            content.append(piece)
                            produced += len(piece)
                        finish = choice.get("finish_reason") or finish
        except httpx.HTTPError as exc:
            if not accepted and not produced:
                raise _Transient(f"{type(exc).__name__} contacting {self.pricing.base_url}") from exc
            finish = None
        if cancelled:
            usage = usage or {"prompt_tokens": estimate_prompt_tokens(body["messages"]),
                              "completion_tokens": produced // 3 + 1, "estimated": True}
            return _Completion("", "cancelled", usage)
        if finish is None:  # interrupted generation: book a conservative estimate, never use the partial text
            usage = {"prompt_tokens": estimate_prompt_tokens(body["messages"]), "completion_tokens": produced // 3 + 1,
                     "estimated": True}
            return _Completion("", "interrupted", usage)
        if usage is None:
            usage = {"prompt_tokens": estimate_prompt_tokens(body["messages"]), "completion_tokens": produced // 3 + 1,
                     "estimated": True}
        return _Completion("".join(content), str(finish), usage)

    def _raise_status(self, status: int, text: str, body: dict[str, Any]) -> None:
        detail = text[:300].replace(self.api_key, "[REDACTED]")
        if status == 400:
            for param in ("reasoning_effort", "thinking"):
                if param in body and param in detail:
                    self._dropped_params.add(param)
                    raise _Transient(f"endpoint rejected '{param}'")
        if status == 429 or status >= 500:
            raise _Transient(f"HTTP {status}: {detail}")
        code = {401: "PROVIDER_AUTH_FAILED", 403: "PROVIDER_AUTH_FAILED", 402: "PROVIDER_INSUFFICIENT_BALANCE"}
        raise ProviderError(code.get(status, "PROVIDER_REQUEST_REJECTED"), f"HTTP {status}: {detail}")

    def _send(self, model: str, messages: list[dict[str, str]], max_tokens: int, json_mode: bool) -> _Completion:
        last = ""
        for attempt in range(TRANSIENT_RETRIES + 1):
            try:
                return self._stream(self._body(model, messages, max_tokens, json_mode))
            except _Transient as exc:
                last = str(exc)
                if attempt < TRANSIENT_RETRIES:
                    time.sleep(2.0 * (attempt + 1))
        raise ProviderError("PROVIDER_UNREACHABLE", last)

    # ------------------------------------------------------------------ metering
    def _memo_key(self, request: ProbeRequest, stage: str, model: str, messages: list[dict[str, str]]) -> str:
        return seal_jcs(SealTag.CYCLE_BRIEF, {"cycle": request.cycle, "stage": stage, "model": model, "messages": messages})

    def _call(
        self, request: ProbeRequest, stage: str, model: str, messages: list[dict[str, str]], max_tokens: int,
        json_mode: bool, hold_id: str,
    ) -> tuple[str, CallUsage]:
        key = self._memo_key(request, stage, model, messages)
        memo = self.budget.db.get_llm_call(key)
        if memo is not None:
            self._progress(f"cycle {request.cycle} {stage}: reused a completed call from the ledger ($0)")
            return memo["content"], CallUsage(model, 0, 0, 0, 0.0, "memo")
        self._progress(f"cycle {request.cycle} {stage}: calling {model}")
        done = self._send(model, messages, max_tokens, json_mode)
        usage = done.usage
        prompt = int(usage.get("prompt_tokens", 0))
        cached = int(usage.get("prompt_cache_hit_tokens", 0)
                     or (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0))
        completion = int(usage.get("completion_tokens", 0))
        if done.finish == "cancelled":
            if prompt > 0 or completion > 0:
                cost = self.pricing.models[model].compute_usd(prompt, cached, completion)
                record = {"prompt_tokens": prompt, "cached_tokens": cached, "completion_tokens": completion,
                          "stage": stage, "estimated": bool(usage.get("estimated"))}
                self.budget.settle(cost, request.role, model, request.cycle, usage=record, hold_id=hold_id,
                                   finish_reason="cancelled")
            raise ProviderError("PROVIDER_CANCELLED", f"{model} stream cancelled by operator")
        if prompt == 0 and completion == 0:
            raise ProviderError("PROVIDER_NO_USAGE", "provider reported no token usage; refusing to settle $0")
        cost = self.pricing.models[model].compute_usd(prompt, cached, completion)
        record = {"prompt_tokens": prompt, "cached_tokens": cached, "completion_tokens": completion, "stage": stage}
        if usage.get("estimated"):
            record["estimated"] = True
        self.budget.settle(cost, request.role, model, request.cycle, usage=record, hold_id=hold_id, finish_reason=done.finish)
        if done.finish == "length":
            raise ProviderError("PROVIDER_TRUNCATED",
                                f"{model} hit the {max_tokens}-token limit (finish_reason=length); output discarded")
        if done.finish == "interrupted" or not done.content.strip():
            raise ProviderError("PROVIDER_EMPTY_OUTPUT", f"{model} returned no usable final content")
        self.budget.db.put_llm_call(key, request.cycle, stage, {"content": done.content, "finish_reason": done.finish,
                                                               "model": model, "usage": record})
        return done.content, CallUsage(model, prompt, cached, completion, cost, done.finish)

    def _worst(self, model: str, messages: list[dict[str, str]], max_tokens: int) -> float:
        p = self.pricing.models[model]
        return (estimate_prompt_tokens(messages) * p.input_usd_per_mtok + max_tokens * p.output_usd_per_mtok) / 1e6

    def _hold(self, request: ProbeRequest, amount: float, label: str) -> str:
        hold_id = self.budget.hold(amount, role=request.role, tier=label, cycle=request.cycle, label=label)
        if hold_id is None:
            raise BudgetExhausted(
                f"cannot hold the worst case ${amount:.4f} (spent ${self.budget.spent_usd:.4f} of "
                f"${self.budget.cap_usd:.2f}, role {request.role})")
        return hold_id

    def stage_a_floor(self) -> int:
        """The smallest reasoning budget worth buying, raised by what this run's completions actually needed."""
        sizes = []
        for row in self.budget.db.billing_rows():
            payload = row["payload"]
            usage = payload.get("usage") or {}
            if payload.get("settled") and str(usage.get("stage", "")).startswith("stage_a"):
                short = payload.get("finish_reason") == "length"
                sizes.append(int(usage.get("completion_tokens", 0))
                             * (STAGE_A_TRUNCATED_HEADROOM if short else STAGE_A_HEADROOM))
        needed = math.ceil(round(max(sizes[-STAGE_A_OBSERVED:], default=0), 3))
        return min(STAGE_A_MAX_TOKENS, max(STAGE_A_SAFE_FLOOR, needed))

    def propose(self, request: ProbeRequest) -> ProbeResponse:
        """Stage A (with one larger retry), then Stage B (with one larger retry on the same, already paid, prose)."""
        reasoner, fast = self.pricing.roles["reasoning"], self.pricing.roles["fast"]
        messages_a = [{"role": "system", "content": request.system_a}, {"role": "user", "content": request.block_c}]
        estimate_b = [{"role": "system", "content": request.system_b}, {"role": "user", "content": "x" * 6000}]
        reserve_b = (self._worst(fast, estimate_b, STAGE_B_MAX_TOKENS)
                     + self._worst(fast, estimate_b, STAGE_B_RETRY_MAX_TOKENS)
                     + self._worst(fast, estimate_b, REPAIR_MAX_TOKENS))
        price = self.pricing.models[reasoner]
        input_a = estimate_prompt_tokens(messages_a) * price.input_usd_per_mtok / 1e6
        usages: list[CallUsage] = []
        previous = 0
        prose: str | None = None
        floor = self.stage_a_floor()
        for attempt, ceiling in enumerate((STAGE_A_MAX_TOKENS, STAGE_A_RETRY_MAX_TOKENS)):
            room = self.budget.available_usd(request.role) - reserve_b - input_a
            max_a = min(ceiling, int(room * 1e6 / price.output_usd_per_mtok)) if room > 0 else 0
            if max_a < max(floor, previous + 1):  # a retry no larger than the truncated call would be truncated too
                needed = input_a + max(floor, previous + 1) * price.output_usd_per_mtok / 1e6 + reserve_b
                raise BudgetExhausted(
                    f"the remaining budget ${self.budget.available_usd(request.role):.4f} cannot fund a complete probe "
                    f"(about ${needed:.4f}: at least {max(floor, previous + 1)} reasoning tokens plus the JSON stage)")
            hold = self._hold(request, self._worst(reasoner, messages_a, max_a) + reserve_b, f"{reasoner}+{fast}")
            try:
                try:
                    stage = "stage_a" if attempt == 0 else "stage_a_retry"
                    prose, usage_a = self._call(request, stage, reasoner, messages_a, max_a, False, hold)
                except ProviderError as exc:
                    if exc.code not in RETRYABLE or attempt:
                        raise
                    previous = max_a
                    continue
                usages.append(usage_a)
                raw, usage_b = self._stage_b(request, fast, prose, hold)
                usages.append(usage_b)
                return ProbeResponse(prose, raw, tuple(usages))
            finally:
                self.budget.release(hold, reason="probe_closed")
        raise ProviderError("PROVIDER_EMPTY_OUTPUT", f"{reasoner} returned no usable analysis")

    def _stage_b(self, request: ProbeRequest, fast: str, prose: str, hold: str) -> tuple[str, CallUsage]:
        messages = [
            {"role": "system", "content": request.system_b},
            {"role": "user", "content": f"Analysis:\n{prose[:1800]}\n\n{request.stage_b_suffix}"},
        ]
        try:
            return self._call(request, "stage_b", fast, messages, STAGE_B_MAX_TOKENS, True, hold)
        except ProviderError as exc:
            if exc.code not in RETRYABLE:
                raise
            return self._call(request, "stage_b_retry", fast, messages, STAGE_B_RETRY_MAX_TOKENS, True, hold)

    def complete(self, system: str, user: str, *, label: str, max_tokens: int = 900) -> tuple[str, CallUsage]:
        """One metered fast-model JSON call outside the search loop (planner, spec commentary)."""
        fast = self.pricing.roles["fast"]
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        request = _SideCall(cycle=0, role=ROLE_SEARCH)
        hold = self._hold(request, self._worst(fast, messages, max_tokens), f"{fast}:{label}")
        try:
            return self._call(request, label, fast, messages, max_tokens, True, hold)
        finally:
            self.budget.release(hold, reason=f"{label}_closed")

    def repair(
        self, request: ProbeRequest, bad: str, error: str, *, attempt: int = 1,
        history: list[tuple[str, str]] | None = None,
    ) -> ProbeResponse:
        fast = self.pricing.roles["fast"]
        attempts = list(history) if history else [(bad, error)]
        blocks = [
            f"Attempt {idx} rejected: {err[:300]}\nRejected JSON:\n{raw_j[:500]}"
            for idx, (raw_j, err) in enumerate(attempts, start=1)
        ]
        user_msg = ("\n\n".join(blocks)
                    + f"\n\n{request.stage_b_suffix}\n"
                    + "Do NOT repeat any rejected JSON above. Return a corrected JSON object only.")
        messages = [{"role": "system", "content": request.system_b}, {"role": "user", "content": user_msg}]
        hold = self._hold(request, self._worst(fast, messages, REPAIR_MAX_TOKENS), f"{fast}:repair_{attempt}")
        try:
            raw, usage = self._call(request, f"repair_{attempt}", fast, messages, REPAIR_MAX_TOKENS, True, hold)
        finally:
            self.budget.release(hold, reason="repair_closed")
        return ProbeResponse("", raw, (usage,))


class LazyDeepSeek:
    """Builds the live client at the first call, so runs decided without a model need no API key."""

    name = "deepseek"

    def __init__(self, budget: BudgetGovernor, pricing_path: str | Path | None = None,
                 progress: Callable[[str], None] | None = None, transport: httpx.BaseTransport | None = None,
                 api_key: str | None = None, should_cancel: Callable[[], bool] | None = None) -> None:
        self._kwargs: dict[str, Any] = {"budget": budget, "pricing_path": pricing_path, "progress": progress,
                                        "transport": transport, "api_key": api_key, "should_cancel": should_cancel}
        self._client: DeepSeekProvider | None = None

    def _get(self) -> DeepSeekProvider:
        if self._client is None:
            self._client = DeepSeekProvider(**self._kwargs)
        return self._client

    def propose(self, request: ProbeRequest) -> ProbeResponse:
        return self._get().propose(request)

    def repair(
        self, request: ProbeRequest, bad: str, error: str, *, attempt: int = 1,
        history: list[tuple[str, str]] | None = None,
    ) -> ProbeResponse:
        return self._get().repair(request, bad, error, attempt=attempt, history=history)
