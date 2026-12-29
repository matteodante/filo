"""Turn a failed conversation turn into a message the user can act on.

Provider errors are classified by type, HTTP status, and the provider's error code, never shown
verbatim: a provider can echo conversation content back in an error body.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from enum import StrEnum
from typing import Any

from pydantic_ai.exceptions import (
    ModelAuthenticationError,
    ModelConnectionError,
    ModelContextWindowExceededError,
    ModelHTTPError,
    ModelNotFoundError,
    ModelOverloadedError,
    ModelQuotaExceededError,
    ModelRateLimitError,
    ModelRequestTimeout,
    ModelServerError,
    ModelTimeoutError,
    ModelUnavailableError,
    UnexpectedModelBehavior,
    UsageLimitExceeded,
)

from filo.auth import AuthError, LoginRequired


class SetupProblem(RuntimeError):
    """Local configuration the turn needs is missing; the message says how to fix it."""


class ContextFull(ValueError):
    """A message does not fit the model's context window even in a fresh session."""


class FailureKind(StrEnum):
    USAGE_LIMIT = "usage_limit"
    LOGIN = "login"
    CONTEXT_FULL = "context_full"
    SETUP = "setup"
    TRANSIENT = "transient"


_NO_RETRY_KINDS = frozenset({FailureKind.LOGIN, FailureKind.SETUP, FailureKind.CONTEXT_FULL})
_RETRY_NOTICE = {
    "en": "Send /retry to try the same message again.",
    "it": "Invia /retry per riprovare con lo stesso messaggio.",
}
_CRISIS_NOTICE = {
    "en": "If you may be in danger, /crisis shows emergency resources.",
    "it": "Se potresti essere in pericolo, /crisis mostra i contatti di emergenza.",
}


@dataclass(frozen=True)
class Failure:
    kind: FailureKind
    message: str
    error_class: str
    locale: str = "en-US"

    def notice(self, *, retry: bool = True, locale: str | None = None) -> str:
        lang = normalize_language(locale or self.locale)
        parts = [self.message]
        if retry and self.kind not in _NO_RETRY_KINDS:
            parts.append(_RETRY_NOTICE[lang])
        parts.append(_CRISIS_NOTICE[lang])
        return " ".join(parts)


_CODEX_USAGE_LIMIT_TYPES = frozenset({"usage_limit_reached", "usage_not_included"})
_QUOTA_CODES = frozenset(
    {
        "insufficient_quota",
        "billing_error",
        "billing_hard_limit_reached",
        "credit_balance_exhausted",
        "organization_spend_limit_exceeded",
        "project_spend_limit_exceeded",
        "organization_usage_limit_exceeded",
    }
)
_CONTEXT_CODES = frozenset(
    {
        "context_length_exceeded",
        "context_window_exceeded",
        "exceed_context_size_error",
        "model_context_window_exceeded",
    }
)
_CONTEXT_MESSAGE_PHRASES = (
    "prompt is too long",
    "input length and max_tokens exceed context limit",
    "exceeds the maximum number of tokens",
    "token count exceeds",
    "input token count",
    "maximum context length",
    "reduce the length of the messages",
    "exceeded max context length",
    "context length exceeded",
    "exceeds the context",
    "context window",
)
_QUOTA_MESSAGE_PHRASES = (
    "credit balance is too low",
    "insufficient credits",
    "quota exceeded",
)
_AUTH_CODES = frozenset(
    {
        "invalid_api_key",
        "invalid_token",
        "token_expired",
        "token_revoked",
        "unauthorized",
        "authentication_error",
        "permission_error",
        "UNAUTHENTICATED",
        "PERMISSION_DENIED",
        "API_KEY_INVALID",
        "invalid_grant",
    }
)
_UNCONDITIONAL_AUTH_CODES = frozenset(
    {"invalid_api_key", "authentication_error", "UNAUTHENTICATED", "API_KEY_INVALID"}
)
_OVERLOADED_CODES = frozenset({"overloaded_error", "overloaded", "server_is_overloaded"})
_RATE_LIMIT_CODES = frozenset(
    {"rate_limit_exceeded", "rate_limit_error", "too_many_requests", "RESOURCE_EXHAUSTED"}
)
_UNAVAILABLE_CODES = frozenset({"service_unavailable", "service_unavailable_error", "UNAVAILABLE"})
_TIMEOUT_ERROR_NAMES = frozenset(
    {
        "APITimeoutError",
        "TimeoutException",
        "ConnectTimeout",
        "ReadTimeout",
        "WriteTimeout",
        "PoolTimeout",
    }
)
_CONNECTION_ERROR_NAMES = frozenset(
    {
        "APIConnectionError",
        "ConnectError",
        "NetworkError",
        "TransportError",
    }
)
PROVIDER_ALIASES = {
    "codex": "codex",
    "openai-codex": "codex",
    "openai": "openai",
    "openai-chat": "openai",
    "openai-responses": "openai",
    "anthropic": "anthropic",
    "google": "google",
    "google-gla": "google",
    "google-vertex": "google",
    "gemini": "google",
    "openrouter": "openrouter",
    "deepseek": "deepseek",
    "ollama": "ollama",
    "local": "local",
}
_PROVIDER_LABELS = {
    "codex": "ChatGPT",
    "openai": "OpenAI",
    "anthropic": "Anthropic",
    "google": "Google",
    "openrouter": "OpenRouter",
    "deepseek": "DeepSeek",
    "ollama": "Ollama",
    "local": "local",
}
_SAFE_PROVIDER_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,31}$")
_MESSAGES: dict[str, dict[str, str]] = {
    "transient": {
        "en": "I couldn't respond. Please try again shortly.",
        "it": "Non sono riuscito a rispondere. Riprova tra poco.",
    },
    "context": {
        "en": (
            "This conversation no longer fits the model's context window. "
            "Send /end to close the session, then send your message again; if it still does not "
            "fit, send a shorter message or choose a model with a larger context window."
        ),
        "it": (
            "Questa conversazione non entra più nella finestra di contesto del modello. "
            "Invia /end per chiudere la sessione, poi rimanda il messaggio; se non entra ancora, "
            "invia un messaggio più breve o scegli un modello con una finestra di contesto più "
            "ampia."
        ),
    },
    "model_not_found": {
        "en": (
            "The configured model was not found by the provider. "
            "Check the model name with `filo setup`."
        ),
        "it": (
            "Il modello configurato non è stato trovato dal provider. "
            "Verifica il nome del modello con `filo setup`."
        ),
    },
    "overloaded": {
        "en": "The model provider is temporarily overloaded. Please try again in a moment.",
        "it": "Il provider del modello è temporaneamente sovraccarico. Riprova tra poco.",
    },
    "rate_limit": {
        "en": "The model provider is rate limiting requests. Please try again in a minute.",
        "it": (
            "Il provider del modello sta limitando la frequenza delle richieste. "
            "Riprova tra un minuto."
        ),
    },
    "unavailable": {
        "en": "The model provider is temporarily unavailable. Please try again shortly.",
        "it": "Il provider del modello è temporaneamente non disponibile. Riprova tra poco.",
    },
    "server_error": {
        "en": "The model provider ran into a server error. Please try again shortly.",
        "it": "Il provider del modello ha restituito un errore del server. Riprova tra poco.",
    },
    "usage_limit_exceeded": {
        "en": (
            "This turn hit the internal step limit before finishing a reply. "
            "Please try sending your message again."
        ),
        "it": (
            "Questo turno ha raggiunto il limite interno di passaggi prima di completare la "
            "risposta. Riprova a inviare il messaggio."
        ),
    },
    "unexpected_behavior": {
        "en": "The model returned an unusable response. Please try again shortly.",
        "it": "Il modello ha restituito una risposta non utilizzabile. Riprova tra poco.",
    },
    "refused": {
        "en": (
            "The model provider refused the request. Please try again later; "
            "if it keeps happening, check the provider's status."
        ),
        "it": (
            "Il provider del modello ha rifiutato la richiesta. "
            "Riprova più tardi; se continua, controlla lo stato del provider."
        ),
    },
}
_PROVIDER_MESSAGES: dict[str, dict[str | None, dict[str, str]]] = {
    "timeout": {
        "local": {
            "en": "The local model server took too long to respond. Please try again shortly.",
            "it": (
                "Il server del modello locale ha impiegato troppo tempo a rispondere. "
                "Riprova tra poco."
            ),
        },
        "ollama": {
            "en": "The Ollama server took too long to respond. Please try again shortly.",
            "it": "Il server Ollama ha impiegato troppo tempo a rispondere. Riprova tra poco.",
        },
        None: {
            "en": "The request to the model provider timed out. Please try again shortly.",
            "it": "La richiesta al provider del modello è scaduta per timeout. Riprova tra poco.",
        },
    },
    "connection": {
        "local": {
            "en": (
                "Could not connect to the local model server. "
                "Make sure it is running and check `FILO_LOCAL_BASE_URL` or `filo doctor`."
            ),
            "it": (
                "Impossibile connettersi al server del modello locale. "
                "Verifica che sia avviato e controlla `FILO_LOCAL_BASE_URL` o `filo doctor`."
            ),
        },
        "ollama": {
            "en": (
                "Could not connect to the Ollama server. "
                "Make sure Ollama is running and check `filo doctor`."
            ),
            "it": (
                "Impossibile connettersi al server Ollama. "
                "Verifica che Ollama sia avviato e controlla `filo doctor`."
            ),
        },
        None: {
            "en": (
                "Could not reach the model provider. "
                "Check your network connection and try again shortly."
            ),
            "it": (
                "Impossibile raggiungere il provider del modello. "
                "Controlla la connessione di rete e riprova tra poco."
            ),
        },
    },
}


def normalize_language(locale: str | None) -> str:
    """Return ``"it"`` for Italian locales and ``"en"`` otherwise."""
    return "it" if isinstance(locale, str) and locale.lower().startswith("it") else "en"


def session_model_name(session: object, configured_model: str | None = None) -> str | None:
    """Resolve a provider-prefixed model identifier for error classification."""
    configured = getattr(session, "configured_model", None)
    if isinstance(configured, str) and configured.strip():
        return configured.strip()
    model = getattr(session, "model", None)
    if isinstance(model, str) and model.strip():
        return model.strip()
    default_model = (
        configured_model.strip()
        if isinstance(configured_model, str) and configured_model.strip()
        else None
    )
    if model is not None:
        system = getattr(model, "system", None)
        name = getattr(model, "model_name", None)
        if system not in {"function", "test"} and not (
            isinstance(name, str) and name.startswith("function:")
        ):
            # `local:` uses OpenAIChatModel whose system is "openai"; keep the
            # configured `local:` provider prefix when it matches.
            if (
                default_model is not None
                and default_model.startswith("local:")
                and (not isinstance(name, str) or default_model == f"local:{name}")
            ):
                return default_model
            if isinstance(name, str) and name:
                prefix, sep, _rest = name.partition(":")
                if sep and prefix.strip().lower() in PROVIDER_ALIASES:
                    return name
                if isinstance(system, str) and system:
                    return f"{system}:{name}"
    return default_model


def classify(
    error: BaseException,
    now: datetime | None = None,
    *,
    provider: str | None = None,
    model: str | None = None,
    locale: str = "en-US",
) -> Failure:
    """Never raises: it runs inside the handlers that keep a listener or the TUI alive."""
    error_class = type(error).__name__
    safe_locale = locale if isinstance(locale, str) else "en-US"
    try:
        return _classify(
            error,
            now or datetime.now(UTC),
            error_class,
            provider=provider,
            model=model,
            locale=safe_locale,
        )
    except Exception:
        lang = normalize_language(safe_locale)
        return Failure(
            FailureKind.TRANSIENT, _MESSAGES["transient"][lang], error_class, safe_locale
        )


def _classify(
    error: BaseException,
    now: datetime,
    error_class: str,
    *,
    provider: str | None,
    model: str | None,
    locale: str,
) -> Failure:
    lang = normalize_language(locale)
    chain = _chain(error)
    if any(isinstance(item, SetupProblem) for item in chain):
        message = next(str(item) for item in chain if isinstance(item, SetupProblem))
        return Failure(FailureKind.SETUP, message, error_class, locale)
    if any(isinstance(item, ContextFull | ModelContextWindowExceededError) for item in chain):
        return Failure(FailureKind.CONTEXT_FULL, _MESSAGES["context"][lang], error_class, locale)

    statuses = {status for item in chain if (status := _status(item)) is not None}
    details = [detail for item in chain if (detail := _error_detail(item)) is not None]
    codes = _error_codes(chain, details)
    resolved_provider = _infer_provider(provider, model, chain)

    if codes & _CONTEXT_CODES or _is_context_overflow_detail(statuses, codes, details):
        return Failure(FailureKind.CONTEXT_FULL, _MESSAGES["context"][lang], error_class, locale)

    has_quota_error = any(isinstance(item, ModelQuotaExceededError) for item in chain)
    has_reset = any(_reset_at(detail, now) is not None for detail in details)
    is_codex_limit = bool(codes & _CODEX_USAGE_LIMIT_TYPES)
    if resolved_provider in {None, "codex"} and (
        is_codex_limit or (has_quota_error and (resolved_provider == "codex" or has_reset))
    ):
        reset = next((at for detail in details if (at := _reset_at(detail, now))), None)
        return Failure(
            FailureKind.USAGE_LIMIT,
            _codex_usage_message(reset, now, lang),
            error_class,
            locale,
        )
    if (
        has_quota_error
        or is_codex_limit
        or 402 in statuses
        or codes & _QUOTA_CODES
        or _is_quota_detail(statuses, codes, details)
    ):
        return Failure(
            FailureKind.USAGE_LIMIT,
            _quota_message(resolved_provider, lang),
            error_class,
            locale,
        )

    codex_oauth_failure = (
        any(isinstance(item, LoginRequired) for item in chain)
        or any(type(item).__name__ == "CredentialsRefreshError" for item in chain)
        or any(isinstance(item, AuthError) and _status(item) in {400, 401} for item in chain)
    )
    if codex_oauth_failure:
        return Failure(
            FailureKind.LOGIN,
            _auth_message("codex", lang),
            error_class,
            locale,
        )

    if (
        _is_model_auth_error(chain, codes)
        or 401 in statuses
        # A 403 is a login problem only when the provider says so; a proxy challenge or a
        # regional block also answers 403, and logging in again would not help.
        or (403 in statuses and bool(codes & _AUTH_CODES))
        or bool(codes & _UNCONDITIONAL_AUTH_CODES)
    ):
        return Failure(
            FailureKind.LOGIN,
            _auth_message(resolved_provider, lang),
            error_class,
            locale,
        )

    if any(isinstance(item, ModelNotFoundError) for item in chain):
        return Failure(FailureKind.SETUP, _MESSAGES["model_not_found"][lang], error_class, locale)

    if (
        any(isinstance(item, ModelOverloadedError) for item in chain)
        or 529 in statuses
        or codes & _OVERLOADED_CODES
    ):
        return Failure(FailureKind.TRANSIENT, _MESSAGES["overloaded"][lang], error_class, locale)

    if (
        any(isinstance(item, ModelRateLimitError) for item in chain)
        or 429 in statuses
        or codes & _RATE_LIMIT_CODES
    ):
        return Failure(FailureKind.TRANSIENT, _MESSAGES["rate_limit"][lang], error_class, locale)

    if (
        any(
            isinstance(item, ModelTimeoutError | ModelRequestTimeout | TimeoutError)
            for item in chain
        )
        or _has_error_name(chain, _TIMEOUT_ERROR_NAMES)
        or bool(statuses & {408, 504})
    ):
        return Failure(
            FailureKind.TRANSIENT,
            _provider_message("timeout", resolved_provider, lang),
            error_class,
            locale,
        )

    if any(
        isinstance(item, ModelConnectionError | ConnectionError) for item in chain
    ) or _has_error_name(chain, _CONNECTION_ERROR_NAMES):
        return Failure(
            FailureKind.TRANSIENT,
            _provider_message("connection", resolved_provider, lang),
            error_class,
            locale,
        )

    if (
        any(isinstance(item, ModelUnavailableError) for item in chain)
        or 503 in statuses
        or codes & _UNAVAILABLE_CODES
    ):
        return Failure(FailureKind.TRANSIENT, _MESSAGES["unavailable"][lang], error_class, locale)

    if any(isinstance(item, ModelServerError) for item in chain) or any(
        500 <= status < 600 for status in statuses
    ):
        return Failure(FailureKind.TRANSIENT, _MESSAGES["server_error"][lang], error_class, locale)

    if any(isinstance(item, UsageLimitExceeded) for item in chain):
        return Failure(
            FailureKind.TRANSIENT,
            _MESSAGES["usage_limit_exceeded"][lang],
            error_class,
            locale,
        )

    if any(isinstance(item, UnexpectedModelBehavior) for item in chain):
        return Failure(
            FailureKind.TRANSIENT,
            _MESSAGES["unexpected_behavior"][lang],
            error_class,
            locale,
        )

    if 403 in statuses:
        return Failure(FailureKind.TRANSIENT, _MESSAGES["refused"][lang], error_class, locale)

    return Failure(FailureKind.TRANSIENT, _MESSAGES["transient"][lang], error_class, locale)


def _normalize_provider(value: str | None) -> str | None:
    if not value or not isinstance(value, str):
        return None
    cleaned = value.strip().rstrip(":").lower()
    if not cleaned:
        return None
    if cleaned in PROVIDER_ALIASES:
        return PROVIDER_ALIASES[cleaned]
    return cleaned if _SAFE_PROVIDER_NAME_RE.fullmatch(cleaned) else None


def _provider_from_model(model: str | None) -> str | None:
    if not model or not isinstance(model, str) or ":" not in model:
        return None
    prefix, _, _rest = model.partition(":")
    return _normalize_provider(prefix)


def _known_provider_from_model(model: str | None) -> str | None:
    if not model or not isinstance(model, str) or ":" not in model:
        return None
    prefix, _, _rest = model.partition(":")
    return PROVIDER_ALIASES.get(prefix.strip().lower())


def _infer_provider(
    provider: str | None, model: str | None, chain: list[BaseException]
) -> str | None:
    if (explicit := _normalize_provider(provider)) is not None:
        return explicit
    if (from_model := _provider_from_model(model)) is not None:
        return from_model
    for item in chain:
        model_name = getattr(item, "model_name", None)
        if (inferred := _known_provider_from_model(model_name)) is not None:
            return inferred
    if any(isinstance(item, AuthError) for item in chain) or any(
        type(item).__name__ == "CredentialsRefreshError" for item in chain
    ):
        return "codex"
    for item in chain:
        module = type(item).__module__ or ""
        if module.startswith("anthropic"):
            return "anthropic"
        if module.startswith("google.genai"):
            return "google"
    return None


def _chain(error: BaseException) -> list[BaseException]:
    chain: list[BaseException] = []
    current: BaseException | None = error
    while current is not None and current not in chain and len(chain) < 8:
        chain.append(current)
        current = current.__cause__ or current.__context__
    return chain


def _has_error_name(chain: list[BaseException], names: frozenset[str]) -> bool:
    return any(cls.__name__ in names for item in chain for cls in type(item).__mro__)


def _status(error: BaseException) -> int | None:
    for name in ("status_code", "status", "code"):
        value = getattr(error, name, None)
        if isinstance(value, int) and not isinstance(value, bool) and 100 <= value <= 599:
            return value
    response = getattr(error, "response", None)
    status_code = getattr(response, "status_code", None)
    if (
        isinstance(status_code, int)
        and not isinstance(status_code, bool)
        and 100 <= status_code <= 599
    ):
        return status_code
    return None


def _error_detail(error: BaseException) -> dict[str, Any] | None:
    body = getattr(error, "body", None)
    if body is None:
        body = getattr(error, "details", None)
    if isinstance(body, str | bytes):
        try:
            body = json.loads(body)
        except ValueError:
            return None
    if not isinstance(body, dict):
        return None
    nested = body.get("error")
    return nested if isinstance(nested, dict) else body


def _error_codes(chain: list[BaseException], details: list[dict[str, Any]]) -> set[str]:
    codes: set[str] = set()
    for detail in details:
        for key in ("type", "code", "status"):
            value = detail.get(key)
            if isinstance(value, str) and value:
                codes.add(value)
        raw_error = detail.get("error")
        if isinstance(raw_error, str) and raw_error:
            codes.add(raw_error)
    for item in chain:
        for attr in ("provider_error_code", "provider_error_type", "code", "type", "status"):
            value = getattr(item, attr, None)
            if isinstance(value, str) and value:
                codes.add(value)
    return codes


def _is_model_auth_error(chain: list[BaseException], codes: set[str]) -> bool:
    for item in chain:
        if not isinstance(item, ModelAuthenticationError):
            continue
        # PydanticAI categorizes every HTTP 403 as ModelAuthenticationError; require an explicit
        # auth error code so regional blocks, proxy challenges, and bare 403s stay non-auth
        # refusals rather than login failures.
        if (
            isinstance(item, ModelHTTPError)
            and item.status_code == 403
            and not (codes & _AUTH_CODES)
        ):
            continue
        return True
    return False


def _detail_messages(details: list[dict[str, Any]]) -> list[str]:
    messages: list[str] = []
    for detail in details:
        message = detail.get("message")
        if isinstance(message, str) and message:
            messages.append(message.lower())
    return messages


def _is_context_overflow_detail(
    statuses: set[int], codes: set[str], details: list[dict[str, Any]]
) -> bool:
    if not (statuses & {400, 413} or codes & {"invalid_request_error", "INVALID_ARGUMENT"}):
        return False
    return any(
        phrase in message
        for message in _detail_messages(details)
        for phrase in _CONTEXT_MESSAGE_PHRASES
    )


def _is_quota_detail(statuses: set[int], codes: set[str], details: list[dict[str, Any]]) -> bool:
    if not (statuses & {400, 402, 429} or codes & {"invalid_request_error", "RESOURCE_EXHAUSTED"}):
        return False
    return any(
        phrase in message
        for message in _detail_messages(details)
        for phrase in _QUOTA_MESSAGE_PHRASES
    )


def _reset_at(detail: dict[str, Any], now: datetime) -> datetime | None:
    resets_at = detail.get("resets_at")
    if isinstance(resets_at, int | float) and not isinstance(resets_at, bool):
        try:
            return datetime.fromtimestamp(resets_at, UTC)
        except (OverflowError, OSError, ValueError):
            return None
    resets_in = detail.get("resets_in_seconds")
    if isinstance(resets_in, int | float) and not isinstance(resets_in, bool) and resets_in >= 0:
        try:
            return now + timedelta(seconds=resets_in)
        except (OverflowError, ValueError):
            return None
    return None


def _provider_label(provider: str | None) -> str | None:
    if provider is None:
        return None
    if provider in _PROVIDER_LABELS:
        return _PROVIDER_LABELS[provider]
    return provider.capitalize()


def _codex_usage_message(reset: datetime | None, now: datetime, lang: str) -> str:
    if reset is None:
        if lang == "it":
            return "Il limite di utilizzo di ChatGPT è stato raggiunto. Riprova più tardi."
        return "The ChatGPT usage limit is reached. Please try again later."
    minutes = max(1, round((reset - now).total_seconds() / 60))
    wait = f"{minutes} min" if minutes < 60 else f"{minutes // 60} h {minutes % 60} min"
    local = reset.astimezone().strftime("%Y-%m-%d %H:%M %Z").strip()
    if lang == "it":
        return (
            f"Il limite di utilizzo di ChatGPT è stato raggiunto. "
            f"Si azzera alle {local} (tra circa {wait})."
        )
    return f"The ChatGPT usage limit is reached. It resets at {local} (in about {wait})."


def _quota_message(provider: str | None, lang: str) -> str:
    label = _provider_label(provider)
    if lang == "it":
        if label:
            return (
                f"Il credito o la quota dell'account {label} sono esauriti. "
                "Controlla la fatturazione o i limiti nel pannello del provider."
            )
        return (
            "Il credito o la quota dell'account del provider sono esauriti. "
            "Controlla la fatturazione o i limiti presso il provider."
        )
    if label:
        return (
            f"The {label} account has run out of credits or quota. "
            "Check your billing or quota settings on the provider's dashboard."
        )
    return (
        "The model provider account has run out of credits or quota. "
        "Check your billing or quota settings with the provider."
    )


def _auth_message(provider: str | None, lang: str) -> str:
    if provider in {None, "codex"}:
        if lang == "it":
            return (
                "L'accesso a ChatGPT manca o non è più valido. "
                "Esegui `filo auth login` sul computer su cui gira Filo."
            )
        return (
            "The ChatGPT login is missing or no longer accepted. "
            "Run `filo auth login` on the computer that runs Filo."
        )
    if provider == "local":
        if lang == "it":
            return (
                "La chiave API del server locale manca o è stata rifiutata. "
                "Aggiornala con `filo setup` o nell'ambiente (`FILO_LOCAL_API_KEY`)."
            )
        return (
            "The local server API key is missing or rejected. "
            "Update it with `filo setup` or your environment (`FILO_LOCAL_API_KEY`)."
        )
    if provider == "ollama":
        if lang == "it":
            return (
                "Il server Ollama ha rifiutato l'autenticazione. "
                "Aggiorna la configurazione con `filo setup` o nell'ambiente."
            )
        return (
            "The Ollama server rejected authentication. "
            "Update your configuration with `filo setup` or your environment."
        )
    label = _provider_label(provider) or "model provider"
    if lang == "it":
        return (
            f"La chiave API di {label} manca o è stata rifiutata. "
            "Aggiornala con `filo setup` o nelle variabili d'ambiente."
        )
    return (
        f"The {label} API key is missing or rejected. "
        "Update it with `filo setup` or your environment."
    )


def _provider_message(kind: str, provider: str | None, lang: str) -> str:
    variants = _PROVIDER_MESSAGES[kind]
    return variants.get(provider, variants[None])[lang]
