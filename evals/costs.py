"""Cost ledger with a hard spending cap for every evaluation model call."""

from __future__ import annotations

import json
import os
import uuid
from collections.abc import AsyncGenerator, Generator
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic_ai.messages import ModelMessage, ModelResponse
from pydantic_ai.models import Model, ModelRequestParameters, StreamedResponse
from pydantic_ai.models.wrapper import WrapperModel
from pydantic_ai.settings import ModelSettings
from pydantic_ai.usage import RequestUsage

from filo.process_lock import exclusive_lock

DEFAULT_LEDGER = Path.home() / ".filo-evals" / "ledger.json"
DEFAULT_BUDGET_USD = 45.0
DEFAULT_RESERVE_USD = 3.0
MILLION = 1_000_000


@dataclass(frozen=True)
class Price:
    """US dollars per million tokens: input, 5-minute cache write, cache read, output."""

    input: float
    cache_write: float
    cache_read: float
    output: float


# Verified list prices (USD per million tokens), updated 2026-12-29.
PRICES: dict[str, Price] = {
    # Anthropic (Dec 2026 + Oct 2026 baseline models)
    "claude-haiku-5-5": Price(0.10, 0.125, 0.01, 0.50),
    "claude-sonnet-5-6": Price(2.0, 2.50, 0.10, 10.0),
    "claude-opus-5-6": Price(4.0, 5.0, 0.20, 20.0),
    "claude-fable-5-2": Price(8.0, 10.0, 0.20, 40.0),
    "claude-sonnet-5-5": Price(2.0, 2.50, 0.20, 10.0),
    "claude-opus-5-5": Price(4.0, 5.0, 0.20, 20.0),
    "claude-opus-4-8": Price(5.0, 6.25, 0.50, 25.0),
    "claude-sonnet-4-6": Price(3.0, 3.75, 0.30, 15.0),
    "claude-haiku-4-5": Price(1.0, 1.25, 0.10, 5.0),
    # OpenAI / Codex
    "gpt-6.2-sol": Price(2.0, 2.50, 0.10, 10.0),
    "gpt-6.3-astra": Price(8.0, 10.0, 0.40, 40.0),
    # Google Gemini
    "gemini-4-neon": Price(3.0, 3.0, 0.15, 15.0),
    "gemini-4-carbon": Price(4.0, 4.0, 0.20, 20.0),
    "gemini-4-hydrogen": Price(1.50, 1.50, 0.075, 7.50),
    "gemini-helium": Price(1.50, 1.50, 0.075, 7.50),
}
LONG_PROMPT_PRICES: dict[str, tuple[int, Price]] = {
    "claude-haiku-5-5": (100_000, Price(0.50, 0.625, 0.05, 2.50)),
    "gpt-6.2-sol": (272_000, Price(4.0, 5.0, 0.20, 15.0)),
    "gpt-6.3-astra": (272_000, Price(16.0, 20.0, 0.80, 60.0)),
}
ZERO_PRICE = Price(0.0, 0.0, 0.0, 0.0)
_GENAI_PROVIDER_ALIASES = {
    "anthropic": "anthropic",
    "openai": "openai",
    "codex": "openai",
    "google": "google",
}


class BudgetExceeded(RuntimeError):
    """Raised before a call or run that would spend beyond the configured cap."""

    # Product code that keeps a session usable after a model failure re-raises this one.
    fatal = True


def _split_price_key(model: str) -> tuple[str | None, str]:
    if ":" not in model:
        return None, model
    prefix, _, name = model.partition(":")
    return prefix, name


def _resolve_mtok(rate: Any, prompt_tokens: int, fallback: float) -> float:
    if rate is None:
        return fallback
    if hasattr(rate, "base") and hasattr(rate, "tiers"):
        value = float(rate.base)
        for tier in rate.tiers:
            if prompt_tokens > tier.start:
                value = float(tier.price)
        return value
    return float(rate)


def _genai_price(
    model_ref: str, prompt_tokens: int, provider_id: str | None = None
) -> Price | None:
    """Fall back to `genai-prices` when a model is not in the pinned `PRICES` table."""
    try:
        from genai_prices import Usage, calc_price
    except ImportError:
        return None
    try:
        calc = calc_price(
            Usage(input_tokens=max(prompt_tokens, 1), output_tokens=1),
            model_ref,
            provider_id=provider_id,
        )
    except LookupError:
        return None
    model_price = calc.model_price
    input_rate = _resolve_mtok(model_price.input_mtok, prompt_tokens, 0.0)
    output_rate = _resolve_mtok(model_price.output_mtok, prompt_tokens, 0.0)
    cache_write = _resolve_mtok(model_price.cache_write_mtok, prompt_tokens, input_rate)
    cache_read = _resolve_mtok(model_price.cache_read_mtok, prompt_tokens, input_rate)
    return Price(input_rate, cache_write, cache_read, output_rate)


def price_for(model: str, prompt_tokens: int) -> Price:
    prefix, name = _split_price_key(model)
    if prefix == "local":
        if not name.strip():
            raise BudgetExceeded(
                f"No verified price for {model}; refusing to call an unpriced model."
            )
        return ZERO_PRICE
    if name in PRICES:
        threshold, long_price = LONG_PROMPT_PRICES.get(name, (None, None))
        if threshold is not None and long_price is not None and prompt_tokens > threshold:
            return long_price
        return PRICES[name]
    provider_id = "anthropic" if prefix is None else _GENAI_PROVIDER_ALIASES.get(prefix)
    if provider_id is not None:
        fallback = _genai_price(name, prompt_tokens, provider_id=provider_id)
        if fallback is not None:
            return fallback
    raise BudgetExceeded(f"No verified price for {model}; refusing to call an unpriced model.")


def usage_cost(model: str, usage: RequestUsage) -> float:
    """Price one request. PydanticAI's input_tokens already include both cache counts."""
    cache_read = usage.cache_read_tokens or 0
    cache_write = usage.cache_write_tokens or 0
    prompt = usage.input_tokens or 0
    uncached = max(prompt - cache_read - cache_write, 0)
    price = price_for(model, prompt)
    return (
        uncached * price.input
        + cache_write * price.cache_write
        + cache_read * price.cache_read
        + (usage.output_tokens or 0) * price.output
    ) / MILLION


def estimate_cost(model: str, calls: int, input_tokens: int, output_tokens: int) -> float:
    """Upper-leaning estimate that assumes no cache hits."""
    price = price_for(model, input_tokens)
    return calls * (input_tokens * price.input + output_tokens * price.output) / MILLION


class Ledger:
    """Append-only JSON spending record kept outside the repository."""

    def __init__(
        self,
        path: Path | None = None,
        budget_usd: float | None = None,
        reserve_usd: float | None = None,
    ) -> None:
        self.path = path or Path(os.getenv("FILO_EVAL_LEDGER", str(DEFAULT_LEDGER)))
        self.budget_usd = (
            budget_usd
            if budget_usd is not None
            else float(os.getenv("FILO_EVAL_BUDGET_USD", str(DEFAULT_BUDGET_USD)))
        )
        self.reserve_usd = (
            reserve_usd
            if reserve_usd is not None
            else float(os.getenv("FILO_EVAL_RESERVE_USD", str(DEFAULT_RESERVE_USD)))
        )
        self.run_id: str | None = None
        self._data = self._read()

    def _read(self) -> dict[str, Any]:
        if not self.path.exists():
            return {"entries": [], "runs": []}
        return json.loads(self.path.read_text(encoding="utf-8"))

    @contextmanager
    def _locked(self) -> Generator[None]:
        """Re-read the ledger under an exclusive lock, so concurrent runs never drop entries."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with exclusive_lock(self.path.with_suffix(".lock")):
            self._data = self._read()
            yield

    def _write(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(".tmp")
        temporary.write_text(json.dumps(self._data, indent=1) + "\n", encoding="utf-8")
        temporary.replace(self.path)

    def _spent_unlocked(self) -> float:
        return sum(entry["usd"] for entry in self._data["entries"])

    @property
    def spent_usd(self) -> float:
        with self._locked():
            return self._spent_unlocked()

    @property
    def remaining_usd(self) -> float:
        return self.budget_usd - self.spent_usd

    def begin_run(self, command: str, estimate_usd: float) -> str:
        """Refuse a run whose estimate does not fit the remaining budget minus the reserve."""
        with self._locked():
            spent = self._spent_unlocked()
            available = self.budget_usd - spent - self.reserve_usd
            if estimate_usd > available:
                raise BudgetExceeded(
                    f"{command}: estimated ${estimate_usd:.2f} exceeds the available "
                    f"${max(available, 0):.2f} (cap ${self.budget_usd:.2f}, spent "
                    f"${spent:.2f}, reserve ${self.reserve_usd:.2f})."
                )
            self.run_id = f"{datetime.now(UTC):%Y%m%dT%H%M%S}-{uuid.uuid4().hex[:6]}"
            self._append_run(command, estimate_usd)
            return self.run_id

    def _append_run(self, command: str, estimate_usd: float) -> None:
        self._data["runs"].append(
            {
                "run_id": self.run_id,
                "command": command,
                "estimate_usd": round(estimate_usd, 4),
                "started_at": datetime.now(UTC).isoformat(),
            }
        )
        self._write()

    def check(self, worst_case_usd: float = 0.0) -> None:
        """Abort before a call once the ledger has reached, or would cross, the hard cap."""
        with self._locked():
            spent = self._spent_unlocked()
        if spent + worst_case_usd >= self.budget_usd:
            raise BudgetExceeded(
                f"Spending cap reached: spent ${spent:.4f} of ${self.budget_usd:.2f}."
            )

    def record(self, model: str, role: str, usage: RequestUsage) -> float:
        usd = usage_cost(model, usage)
        with self._locked():
            self._append_entry(model, role, usage, usd)
        return usd

    def _append_entry(self, model: str, role: str, usage: RequestUsage, usd: float) -> None:
        self._data["entries"].append(
            {
                "at": datetime.now(UTC).isoformat(),
                "run_id": self.run_id,
                "role": role,
                "model": model,
                "input_tokens": usage.input_tokens or 0,
                "cache_read_tokens": usage.cache_read_tokens or 0,
                "cache_write_tokens": usage.cache_write_tokens or 0,
                "output_tokens": usage.output_tokens or 0,
                "usd": usd,
            }
        )
        self._write()

    def summary(self, run_id: str | None = None) -> dict[str, dict[str, float]]:
        """Token and dollar totals per role:model, optionally for one run."""
        totals: dict[str, dict[str, float]] = {}
        with self._locked():
            pass
        for entry in self._data["entries"]:
            if run_id is not None and entry["run_id"] != run_id:
                continue
            bucket = totals.setdefault(
                f"{entry['role']}:{entry['model']}",
                {
                    "calls": 0,
                    "input_tokens": 0,
                    "cache_read_tokens": 0,
                    "cache_write_tokens": 0,
                    "output_tokens": 0,
                    "usd": 0.0,
                },
            )
            bucket["calls"] += 1
            for key in ("input_tokens", "cache_read_tokens", "cache_write_tokens", "output_tokens"):
                bucket[key] += entry[key]
            bucket["usd"] += entry["usd"]
        return totals


class MeteredModel(WrapperModel):
    """Checks the cap before every request and records the usage of every response."""

    def __init__(
        self,
        wrapped: Model,
        *,
        ledger: Ledger,
        price_key: str,
        role: str,
        max_output_tokens: int,
    ) -> None:
        super().__init__(wrapped)
        price_for(price_key, 0)
        self.ledger = ledger
        self.price_key = price_key
        self.role = role
        self.max_output_tokens = max_output_tokens

    def _guard(self) -> None:
        self.ledger.check(estimate_cost(self.price_key, 1, 0, self.max_output_tokens))

    async def request(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
    ) -> ModelResponse:
        self._guard()
        response = await super().request(messages, model_settings, model_request_parameters)
        self.ledger.record(self.price_key, self.role, response.usage)
        return response

    @asynccontextmanager
    async def request_stream(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
        run_context: Any = None,
    ) -> AsyncGenerator[StreamedResponse]:
        self._guard()
        async with super().request_stream(
            messages, model_settings, model_request_parameters, run_context
        ) as stream:
            try:
                yield stream
            finally:
                self.ledger.record(self.price_key, self.role, stream.usage)
