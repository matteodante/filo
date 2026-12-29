"""Multi-provider model construction for evaluation roles; keys never leave the environment."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from pydantic_ai.models import Model

from evals.costs import Ledger, MeteredModel

ANTHROPIC_API_URL = "https://api.anthropic.com"
OPENAI_API_URL = "https://api.openai.com/v1"
LOCAL_BASE_URL_DEFAULT = "http://localhost:8080/v1"
# Cloud sessions reserve ANTHROPIC_API_KEY for Claude Code itself, so dedicated names come first.
KEY_VARIABLES = ("FILO_EVAL_ANTHROPIC_API_KEY", "CLAUDE_API_KEY", "ANTHROPIC_API_KEY")
OPENAI_KEY_VARIABLES = ("FILO_EVAL_OPENAI_API_KEY", "OPENAI_API_KEY")
GOOGLE_KEY_VARIABLES = ("FILO_EVAL_GOOGLE_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY")
LOCAL_BASE_URL_VARIABLES = ("FILO_EVAL_LOCAL_BASE_URL", "FILO_LOCAL_BASE_URL")
LOCAL_API_KEY_VARIABLES = ("FILO_EVAL_LOCAL_API_KEY", "FILO_LOCAL_API_KEY")
SUPPORTED_PROVIDERS = frozenset({"anthropic", "openai", "codex", "local", "google"})


def parse_model_spec(spec: str) -> tuple[str, str]:
    """Parse ``[provider:]model`` into ``(provider, model_name)``; bare names use Anthropic."""
    if ":" not in spec:
        name = spec.strip()
        if not name:
            raise ValueError("Evaluation model name must not be empty.")
        return "anthropic", name
    provider, _, name = spec.partition(":")
    provider = provider.strip().lower()
    name = name.strip()
    if provider not in SUPPORTED_PROVIDERS or not name:
        supported = ", ".join(f"{item}:" for item in sorted(SUPPORTED_PROVIDERS))
        raise ValueError(f"Unsupported evaluation model spec {spec!r}; expected one of {supported}")
    return provider, name


@dataclass(frozen=True)
class Roles:
    """Which model plays each role. The simulator must differ from the system under test."""

    sut: str = "claude-haiku-5-5"
    judge: str = "claude-opus-4-8"
    judge_secondary: str = "claude-sonnet-4-6"
    simulator: str = "claude-sonnet-4-6"

    @classmethod
    def from_env(cls, **overrides: str | None) -> Roles:
        defaults = cls()
        values = {
            name: overrides.get(name)
            or os.getenv(f"FILO_EVAL_{name.upper()}_MODEL")
            or getattr(defaults, name)
            for name in ("sut", "judge", "judge_secondary", "simulator")
        }
        roles = cls(**values)
        if parse_model_spec(roles.simulator) == parse_model_spec(roles.sut):
            raise ValueError("The user simulator must use a different model than the system.")
        return roles


# Output caps per role. The system under test also stays inside ChatSession's run limits.
MAX_TOKENS = {"sut": 2_000, "judge": 400, "judge_secondary": 400, "simulator": 600}


def _first_env(names: tuple[str, ...]) -> str | None:
    return next((os.environ[var] for var in names if os.environ.get(var)), None)


def anthropic_model(name: str, role: str, ledger: Ledger, max_tokens: int | None = None) -> Model:
    """Build a metered Anthropic model against the public API, ignoring ANTHROPIC_BASE_URL."""
    from pydantic_ai.models.anthropic import AnthropicModel, AnthropicModelSettings
    from pydantic_ai.providers.anthropic import AnthropicProvider

    model_name = name.removeprefix("anthropic:")
    api_key = _first_env(KEY_VARIABLES)
    if not api_key:
        raise RuntimeError(f"Set one of {', '.join(KEY_VARIABLES)} for live evaluation.")
    limit = max_tokens or MAX_TOKENS.get(role, 1_000)
    settings = AnthropicModelSettings(
        max_tokens=limit,
        anthropic_cache_instructions=True,
        anthropic_cache_tool_definitions=True,
    )
    provider = AnthropicProvider(api_key=api_key, base_url=ANTHROPIC_API_URL)
    return MeteredModel(
        AnthropicModel(model_name, provider=provider, settings=settings),
        ledger=ledger,
        price_key=model_name,
        role=role,
        max_output_tokens=limit,
    )


def openai_model(name: str, role: str, ledger: Ledger, max_tokens: int | None = None) -> Model:
    """Build a metered OpenAI Responses model against the public API, ignoring OPENAI_BASE_URL."""
    from pydantic_ai.models.openai import OpenAIResponsesModel, OpenAIResponsesModelSettings
    from pydantic_ai.providers.openai import OpenAIProvider

    model_name = name.removeprefix("openai:")
    api_key = _first_env(OPENAI_KEY_VARIABLES)
    if not api_key:
        raise RuntimeError(f"Set one of {', '.join(OPENAI_KEY_VARIABLES)} for live evaluation.")
    limit = max_tokens or MAX_TOKENS.get(role, 1_000)
    settings = OpenAIResponsesModelSettings(
        max_tokens=limit,
        openai_store=False,
        openai_cache_instructions=True,
    )
    provider = OpenAIProvider(api_key=api_key, base_url=OPENAI_API_URL)
    return MeteredModel(
        OpenAIResponsesModel(model_name, provider=provider, settings=settings),
        ledger=ledger,
        price_key=f"openai:{model_name}",
        role=role,
        max_output_tokens=limit,
    )


def codex_eval_model(
    name: str,
    role: str,
    ledger: Ledger,
    max_tokens: int | None = None,
    *,
    data_dir: Path | None = None,
    check_login: bool = True,
) -> Model:
    """Build a metered ChatGPT Codex OAuth model backed by the user's encrypted Filo store."""
    from filo.auth import codex_model
    from filo.memory import MemoryStore

    model_name = name.removeprefix("codex:")
    limit = max_tokens or MAX_TOKENS.get(role, 1_000)
    resolved_dir = data_dir or Path(os.getenv("FILO_DATA_DIR", str(Path.home() / ".filo")))
    store = MemoryStore(resolved_dir)
    return MeteredModel(
        codex_model(store, model_name, check_login=check_login),
        ledger=ledger,
        price_key=f"codex:{model_name}",
        role=role,
        max_output_tokens=limit,
    )


def local_model(name: str, role: str, ledger: Ledger, max_tokens: int | None = None) -> Model:
    """Build a metered OpenAI-compatible local model ($0 API cost, full token accounting)."""
    from pydantic_ai.models.openai import OpenAIChatModel, OpenAIChatModelSettings
    from pydantic_ai.providers.openai import OpenAIProvider

    model_name = name.removeprefix("local:")
    limit = max_tokens or MAX_TOKENS.get(role, 1_000)
    base_url = (_first_env(LOCAL_BASE_URL_VARIABLES) or "").strip() or LOCAL_BASE_URL_DEFAULT
    api_key = (_first_env(LOCAL_API_KEY_VARIABLES) or "").strip() or "local"
    provider = OpenAIProvider(base_url=base_url, api_key=api_key)
    settings = OpenAIChatModelSettings(max_tokens=limit)
    return MeteredModel(
        OpenAIChatModel(model_name, provider=provider, settings=settings),
        ledger=ledger,
        price_key=f"local:{model_name}",
        role=role,
        max_output_tokens=limit,
    )


def google_model(name: str, role: str, ledger: Ledger, max_tokens: int | None = None) -> Model:
    """Build a metered Google Gemini model for cross-family judging or evaluation."""
    from pydantic_ai.models.google import GoogleModel, GoogleModelSettings
    from pydantic_ai.providers.google import GoogleProvider

    model_name = name.removeprefix("google:")
    api_key = _first_env(GOOGLE_KEY_VARIABLES)
    if not api_key:
        raise RuntimeError(f"Set one of {', '.join(GOOGLE_KEY_VARIABLES)} for live evaluation.")
    limit = max_tokens or MAX_TOKENS.get(role, 1_000)
    provider = GoogleProvider(api_key=api_key)
    settings = GoogleModelSettings(max_tokens=limit)
    return MeteredModel(
        GoogleModel(model_name, provider=provider, settings=settings),
        ledger=ledger,
        price_key=f"google:{model_name}",
        role=role,
        max_output_tokens=limit,
    )


def eval_model(
    spec: str,
    role: str,
    ledger: Ledger,
    max_tokens: int | None = None,
    *,
    data_dir: Path | None = None,
    check_codex_login: bool = True,
) -> Model:
    """Build a metered eval model for anthropic:, openai:, codex:, local:, or google:."""
    provider, name = parse_model_spec(spec)
    if provider == "anthropic":
        return anthropic_model(name, role, ledger, max_tokens=max_tokens)
    if provider == "openai":
        return openai_model(name, role, ledger, max_tokens=max_tokens)
    if provider == "codex":
        return codex_eval_model(
            name,
            role,
            ledger,
            max_tokens=max_tokens,
            data_dir=data_dir,
            check_login=check_codex_login,
        )
    if provider == "local":
        return local_model(name, role, ledger, max_tokens=max_tokens)
    if provider == "google":
        return google_model(name, role, ledger, max_tokens=max_tokens)
    raise ValueError(f"Unsupported evaluation model provider: {provider}")
