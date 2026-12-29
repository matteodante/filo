from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import anthropic
import httpx2
import openai
import pytest
from google.genai import errors as google_errors
from pydantic_ai.exceptions import (
    ContentFilterError,
    ModelAuthenticationError,
    ModelConnectionError,
    ModelContextWindowExceededError,
    ModelEmptyResponseError,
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
from pydantic_ai.models.function import FunctionModel
from test_telegram_delivery import USER_TEXT, FakeBotApi, _archived_user_messages, _channel, _update

import filo.auth as auth
from filo.chat import ChatSession
from filo.failures import (
    PROVIDER_ALIASES,
    ContextFull,
    FailureKind,
    SetupProblem,
    classify,
    normalize_language,
    session_model_name,
)
from filo.memory import MemoryMode, MemoryStore, TelegramDelivery
from filo.protocol import ProtocolPack
from filo.telegram import (
    CONSENT_VERSION,
    TELEGRAM_SECRET,
    TelegramBot,
    TelegramChannel,
    _ConfigurationChanged,
)

NOW = datetime(2026, 10, 16, 12, 0, tzinfo=UTC)
PRIVATE_CANARY = "PRIVATE_USER_CONFESSION_CANARY_98765"


def _http(
    status: int,
    body: object = None,
    *,
    model_name: str = "gpt-5.6-sol",
    provider_error_code: str | None = None,
    provider_error_type: str | None = None,
) -> ModelHTTPError:
    return ModelHTTPError(
        status_code=status,
        model_name=model_name,
        body=body,
        provider_error_code=provider_error_code,
        provider_error_type=provider_error_type,
    )


def _dummy_request() -> httpx2.Request:
    return httpx2.Request("POST", "https://api.example.invalid/v1/responses")


def test_usage_limit_reports_when_it_resets() -> None:
    relative = classify(
        _http(429, {"error": {"type": "usage_limit_reached", "resets_in_seconds": 7_500}}), NOW
    )
    absolute = classify(
        _http(429, {"error": {"type": "usage_limit_reached", "resets_at": NOW.timestamp() + 600}}),
        NOW,
    )
    unknown = classify(_http(429, {"error": {"type": "usage_limit_reached"}}), NOW)

    assert relative.kind is FailureKind.USAGE_LIMIT
    assert "in about 2 h 5 min" in relative.message
    assert "in about 10 min" in absolute.message
    assert "try again later" in unknown.message


def test_rate_limit_without_a_usage_limit_is_transient() -> None:
    failure = classify(_http(429, {"error": {"code": "rate_limit_exceeded"}}), NOW)

    assert failure.kind is FailureKind.TRANSIENT
    assert "rate limiting" in failure.message


@pytest.mark.parametrize(
    "error",
    [
        auth.LoginRequired("Not logged in."),
        auth._HTTPError(400, '{"error": "invalid_grant"}'),
        _http(401),
        _http(403, {"error": {"code": "invalid_token"}}),
    ],
)
def test_login_problems_ask_for_filo_auth_login(error: Exception) -> None:
    failure = classify(error, NOW)

    assert failure.kind is FailureKind.LOGIN
    assert "filo auth login" in failure.message
    assert "/retry" not in failure.notice()
    assert "/crisis" in failure.notice()


def test_login_problem_is_found_through_a_wrapping_error() -> None:
    try:
        try:
            raise _http(401)
        except ModelHTTPError as cause:
            raise RuntimeError("wrapped") from cause
    except RuntimeError as error:
        assert classify(error, NOW).kind is FailureKind.LOGIN


def test_a_403_without_an_auth_code_is_not_a_login_problem() -> None:
    failure = classify(_http(403, f"<html>challenge {PRIVATE_CANARY}</html>"), NOW)

    assert failure.kind is FailureKind.TRANSIENT
    assert "refused" in failure.message
    assert PRIVATE_CANARY not in failure.notice()
    assert "/retry" in failure.notice()
    assert "/crisis" in failure.notice()


def test_categorized_403_html_challenge_is_not_a_login_problem() -> None:
    error = ModelHTTPError.for_category(
        ModelAuthenticationError,
        status_code=403,
        model_name="gpt-6.2-sol",
        body=f"<html>WAF challenge {PRIVATE_CANARY}</html>",
    )
    failure = classify(error, NOW, model="codex:gpt-6.2-sol")

    assert failure.kind is FailureKind.TRANSIENT
    assert "refused" in failure.message
    assert PRIVATE_CANARY not in failure.notice()


@pytest.mark.parametrize(
    "detail",
    [
        {"type": "usage_limit_reached", "resets_in_seconds": float("inf")},
        {"type": "usage_limit_reached", "resets_in_seconds": 10**30},
        {"type": "usage_limit_reached", "resets_at": float("inf")},
        {"type": "usage_limit_reached", "resets_at": 10**30},
        {"type": "usage_limit_reached", "resets_at": float("nan")},
    ],
)
def test_classify_never_raises_on_extreme_reset_times(detail: dict[str, object]) -> None:
    failure = classify(_http(429, {"error": detail}), NOW)

    assert failure.kind in {FailureKind.USAGE_LIMIT, FailureKind.TRANSIENT}
    assert failure.notice()


def test_an_unreachable_token_endpoint_is_transient() -> None:
    assert classify(auth.AuthError("network down"), NOW).kind is FailureKind.TRANSIENT


@pytest.mark.parametrize(
    "error",
    [
        ContextFull("too long"),
        _http(400, {"error": {"code": "context_length_exceeded", "message": "user text"}}),
    ],
)
def test_a_full_context_points_to_end(error: Exception) -> None:
    failure = classify(error, NOW)

    assert failure.kind is FailureKind.CONTEXT_FULL
    assert "/end" in failure.message
    assert "/retry" not in failure.notice()
    assert "/crisis" in failure.notice()


def test_setup_problem_keeps_its_instruction() -> None:
    failure = classify(SetupProblem("Run `filo memory model install`."), NOW)

    assert failure.kind is FailureKind.SETUP
    assert failure.message == "Run `filo memory model install`."
    assert "/retry" not in failure.notice()
    assert "/crisis" in failure.notice()


def test_provider_text_never_reaches_the_notice() -> None:
    failure = classify(_http(500, {"error": {"message": "echo of a private message"}}), NOW)

    assert failure.kind is FailureKind.TRANSIENT
    assert "private" not in failure.notice()
    assert "/retry" in failure.notice()
    assert "/crisis" in failure.notice()


@pytest.mark.parametrize("locale", ["en-US", "it-IT"])
@pytest.mark.parametrize(
    ("kwargs", "error", "expected_en", "expected_it", "expect_codex"),
    [
        (
            {"model": "codex:gpt-6.2-sol"},
            _http(401, {"error": {"message": PRIVATE_CANARY}}),
            "filo auth login",
            "filo auth login",
            True,
        ),
        (
            {"provider": "codex"},
            ModelAuthenticationError("gpt-6.2-sol", PRIVATE_CANARY),
            "filo auth login",
            "filo auth login",
            True,
        ),
        (
            {"model": "openai:gpt-5"},
            _http(401, {"error": {"code": "invalid_api_key", "message": PRIVATE_CANARY}}),
            "OpenAI API key",
            "chiave API di OpenAI",
            False,
        ),
        (
            {"provider": "anthropic"},
            ModelHTTPError.for_category(
                ModelAuthenticationError,
                status_code=403,
                model_name="claude-fable-5-1",
                body={"error": {"type": "permission_error", "message": PRIVATE_CANARY}},
            ),
            "Anthropic API key",
            "chiave API di Anthropic",
            False,
        ),
        (
            {"model": "google:gemini-helium"},
            google_errors.ClientError(
                401,
                {"error": {"code": 401, "status": "UNAUTHENTICATED", "message": PRIVATE_CANARY}},
            ),
            "Google API key",
            "chiave API di Google",
            False,
        ),
        (
            {"model": "google-gla:gemini-helium"},
            _http(403, {"error": {"status": "PERMISSION_DENIED", "message": PRIVATE_CANARY}}),
            "Google API key",
            "chiave API di Google",
            False,
        ),
        (
            {"model": "openrouter:anthropic/claude-fable-5-1"},
            _http(401, {"error": {"message": PRIVATE_CANARY}}),
            "OpenRouter API key",
            "chiave API di OpenRouter",
            False,
        ),
        (
            {"model": "local:qwen3"},
            _http(401, {"error": {"message": PRIVATE_CANARY}}),
            "FILO_LOCAL_API_KEY",
            "FILO_LOCAL_API_KEY",
            False,
        ),
        (
            {"model": "ollama:llama3"},
            ModelAuthenticationError("llama3", PRIVATE_CANARY),
            "Ollama",
            "Ollama",
            False,
        ),
    ],
)
def test_provider_aware_auth_errors_in_en_and_it(
    locale: str,
    kwargs: dict[str, str],
    error: Exception,
    expected_en: str,
    expected_it: str,
    expect_codex: bool,
) -> None:
    failure = classify(error, NOW, locale=locale, **kwargs)
    notice = failure.notice()

    assert failure.kind is FailureKind.LOGIN
    assert PRIVATE_CANARY not in notice
    assert "/retry" not in notice
    assert "/crisis" in notice
    expected = expected_it if locale == "it-IT" else expected_en
    assert expected in failure.message
    if expect_codex:
        assert "filo auth login" in failure.message
    else:
        assert "filo auth login" not in failure.message
        assert "filo setup" in failure.message


@pytest.mark.parametrize("locale", ["en-US", "it-IT"])
@pytest.mark.parametrize(
    ("kwargs", "error", "expected_provider_token"),
    [
        (
            {"model": "openai:gpt-5"},
            _http(
                429,
                {
                    "error": {
                        "code": "insufficient_quota",
                        "type": "insufficient_quota",
                        "message": PRIVATE_CANARY,
                    }
                },
            ),
            "OpenAI",
        ),
        (
            {"provider": "openai"},
            ModelQuotaExceededError("gpt-5", PRIVATE_CANARY),
            "OpenAI",
        ),
        (
            {"model": "openrouter:openai/gpt-5"},
            _http(402, {"error": {"message": PRIVATE_CANARY}}),
            "OpenRouter",
        ),
        (
            {"model": "anthropic:claude-fable-5-1"},
            _http(
                400,
                {
                    "type": "error",
                    "error": {
                        "type": "invalid_request_error",
                        "message": f"Your credit balance is too low ({PRIVATE_CANARY})",
                    },
                },
            ),
            "Anthropic",
        ),
        (
            {"model": "anthropic:claude-fable-5-1"},
            _http(402, {"error": {"type": "billing_error", "message": PRIVATE_CANARY}}),
            "Anthropic",
        ),
        (
            {"model": "google:gemini-helium"},
            ModelHTTPError.for_category(
                ModelQuotaExceededError,
                status_code=429,
                model_name="gemini-helium",
                body={"error": {"status": "RESOURCE_EXHAUSTED", "message": PRIVATE_CANARY}},
            ),
            "Google",
        ),
    ],
)
def test_quota_and_payment_errors_are_not_transient(
    locale: str,
    kwargs: dict[str, str],
    error: Exception,
    expected_provider_token: str,
) -> None:
    failure = classify(error, NOW, locale=locale, **kwargs)
    notice = failure.notice()

    assert failure.kind is FailureKind.USAGE_LIMIT
    assert expected_provider_token in failure.message
    assert "ChatGPT" not in failure.message
    assert PRIVATE_CANARY not in notice
    assert "/crisis" in notice


@pytest.mark.parametrize("locale", ["en-US", "it-IT"])
def test_codex_usage_limit_localized_en_and_it(locale: str) -> None:
    error = ModelHTTPError.for_category(
        ModelQuotaExceededError,
        status_code=429,
        model_name="gpt-6.2-sol",
        body={
            "error": {
                "type": "usage_limit_reached",
                "resets_in_seconds": 900,
                "message": PRIVATE_CANARY,
            }
        },
    )

    failure = classify(error, NOW, model="codex:gpt-6.2-sol", locale=locale)
    notice = failure.notice()

    assert failure.kind is FailureKind.USAGE_LIMIT
    assert "ChatGPT" in failure.message
    assert "15 min" in failure.message
    assert PRIVATE_CANARY not in notice
    assert "/crisis" in notice
    if locale == "it-IT":
        assert "tra circa 15 min" in failure.message
        assert "Invia /retry" in notice
    else:
        assert "in about 15 min" in failure.message
        assert "Send /retry" in notice


@pytest.mark.parametrize("locale", ["en-US", "it-IT"])
@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        (
            {"model": "openai:gpt-5"},
            _http(429, {"error": {"code": "rate_limit_exceeded", "message": PRIVATE_CANARY}}),
        ),
        (
            {"model": "anthropic:claude-fable-5-1"},
            ModelRateLimitError("claude-fable-5-1", PRIVATE_CANARY),
        ),
        (
            {"model": "google:gemini-helium"},
            google_errors.ClientError(
                429,
                {
                    "error": {
                        "code": 429,
                        "status": "RESOURCE_EXHAUSTED",
                        "message": PRIVATE_CANARY,
                    }
                },
            ),
        ),
        (
            {"model": "openrouter:openai/gpt-5"},
            _http(429, {"error": {"message": PRIVATE_CANARY}}),
        ),
    ],
)
def test_rate_limit_errors_stay_transient_across_providers(
    locale: str, kwargs: dict[str, str], error: Exception
) -> None:
    failure = classify(error, NOW, locale=locale, **kwargs)
    notice = failure.notice()

    assert failure.kind is FailureKind.TRANSIENT
    assert PRIVATE_CANARY not in notice
    assert "/retry" in notice
    assert "/crisis" in notice
    if locale == "it-IT":
        assert "frequenza" in failure.message
    else:
        assert "rate limiting" in failure.message


@pytest.mark.parametrize("locale", ["en-US", "it-IT"])
@pytest.mark.parametrize(
    "error",
    [
        _http(529, {"error": {"type": "overloaded_error", "message": PRIVATE_CANARY}}),
        _http(200, {"error": {"type": "overloaded_error", "message": PRIVATE_CANARY}}),
        ModelOverloadedError("claude-fable-5-1", PRIVATE_CANARY),
        ModelHTTPError.for_category(
            ModelOverloadedError,
            status_code=529,
            model_name="claude-fable-5-1",
            body={"error": {"type": "overloaded_error", "message": PRIVATE_CANARY}},
        ),
    ],
)
def test_overloaded_errors_classify_as_transient(locale: str, error: Exception) -> None:
    failure = classify(error, NOW, model="anthropic:claude-fable-5-1", locale=locale)
    notice = failure.notice()

    assert failure.kind is FailureKind.TRANSIENT
    assert PRIVATE_CANARY not in notice
    assert "/retry" in notice
    assert "/crisis" in notice
    assert ("sovraccarico" if locale == "it-IT" else "overloaded") in failure.message


@pytest.mark.parametrize("locale", ["en-US", "it-IT"])
@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        (
            {"model": "openai:gpt-5"},
            ModelContextWindowExceededError("gpt-5", PRIVATE_CANARY),
        ),
        (
            {"model": "openai:gpt-5"},
            ModelHTTPError.for_category(
                ModelContextWindowExceededError,
                status_code=400,
                model_name="gpt-5",
                body={"error": {"code": "context_length_exceeded", "message": PRIVATE_CANARY}},
            ),
        ),
        (
            {"model": "local:qwen3"},
            _http(
                400,
                {
                    "error": {
                        "type": "exceed_context_size_error",
                        "message": f"request exceeds n_ctx: {PRIVATE_CANARY}",
                    }
                },
            ),
        ),
        (
            {"model": "anthropic:claude-fable-5-1"},
            _http(
                400,
                {
                    "type": "error",
                    "error": {
                        "type": "invalid_request_error",
                        "message": f"prompt is too long: 215000 tokens > 200000 ({PRIVATE_CANARY})",
                    },
                },
            ),
        ),
        (
            {"model": "google:gemini-helium"},
            _http(
                400,
                {
                    "error": {
                        "code": 400,
                        "status": "INVALID_ARGUMENT",
                        "message": (
                            f"The input token count (1500000) exceeds the maximum number of "
                            f"tokens allowed ({PRIVATE_CANARY})."
                        ),
                    }
                },
            ),
        ),
        (
            {"model": "google:gemini-helium"},
            google_errors.ClientError(
                400,
                {
                    "error": {
                        "code": 400,
                        "status": "INVALID_ARGUMENT",
                        "message": (
                            f"The input token count (1500000) exceeds the maximum number of "
                            f"tokens allowed ({PRIVATE_CANARY})."
                        ),
                    }
                },
            ),
        ),
        (
            {"model": "openrouter:qwen/qwen3"},
            _http(
                400,
                {
                    "error": {
                        "message": (
                            f"This model's maximum context length is 32768 ({PRIVATE_CANARY})"
                        )
                    }
                },
            ),
        ),
    ],
)
def test_context_overflow_across_providers_in_en_and_it(
    locale: str, kwargs: dict[str, str], error: Exception
) -> None:
    failure = classify(error, NOW, locale=locale, **kwargs)
    notice = failure.notice()

    assert failure.kind is FailureKind.CONTEXT_FULL
    assert "/end" in failure.message
    assert PRIVATE_CANARY not in notice
    assert "/retry" not in notice
    assert "/crisis" in notice


def test_context_overflow_phrase_in_500_or_unrelated_400_is_not_misclassified() -> None:
    server_echo = classify(
        _http(500, {"error": {"message": f"prompt is too long {PRIVATE_CANARY}"}}),
        NOW,
        model="anthropic:claude-fable-5-1",
    )
    bad_arg = classify(
        _http(
            400,
            {
                "error": {
                    "code": 400,
                    "status": "INVALID_ARGUMENT",
                    "message": f"Invalid tool schema field {PRIVATE_CANARY}",
                }
            },
        ),
        NOW,
        model="google:gemini-helium",
    )

    assert server_echo.kind is FailureKind.TRANSIENT
    assert bad_arg.kind is FailureKind.TRANSIENT
    assert PRIVATE_CANARY not in server_echo.notice()
    assert PRIVATE_CANARY not in bad_arg.notice()


@pytest.mark.parametrize("locale", ["en-US", "it-IT"])
@pytest.mark.parametrize(
    ("kwargs", "error", "expected_en", "expected_it"),
    [
        (
            {"model": "local:qwen3"},
            httpx2.ConnectError(f"refused {PRIVATE_CANARY}"),
            "FILO_LOCAL_BASE_URL",
            "FILO_LOCAL_BASE_URL",
        ),
        (
            {"model": "local:qwen3"},
            openai.APIConnectionError(message=PRIVATE_CANARY, request=_dummy_request()),
            "local model server",
            "server del modello locale",
        ),
        (
            {"model": "ollama:llama3"},
            ModelConnectionError("llama3", PRIVATE_CANARY),
            "Ollama",
            "Ollama",
        ),
        (
            {"model": "ollama:llama3"},
            httpx2.ConnectError(f"refused {PRIVATE_CANARY}"),
            "filo doctor",
            "filo doctor",
        ),
        (
            {"model": "anthropic:claude-fable-5-1"},
            anthropic.APIConnectionError(message=PRIVATE_CANARY, request=_dummy_request()),
            "network connection",
            "connessione di rete",
        ),
        (
            {"model": "local:qwen3"},
            ModelTimeoutError("qwen3", PRIVATE_CANARY),
            "local model server",
            "server del modello locale",
        ),
        (
            {"model": "ollama:llama3"},
            ModelRequestTimeout("llama3", 60.0),
            "Ollama",
            "Ollama",
        ),
        (
            {"model": "openai:gpt-5"},
            openai.APITimeoutError(request=_dummy_request()),
            "timed out",
            "timeout",
        ),
    ],
)
def test_connection_and_timeout_errors_are_provider_clear_and_leak_free(
    locale: str,
    kwargs: dict[str, str],
    error: Exception,
    expected_en: str,
    expected_it: str,
) -> None:
    failure = classify(error, NOW, locale=locale, **kwargs)
    notice = failure.notice()

    assert failure.kind is FailureKind.TRANSIENT
    assert PRIVATE_CANARY not in notice
    assert "/retry" in notice
    assert "/crisis" in notice
    assert (expected_it if locale == "it-IT" else expected_en) in failure.message


@pytest.mark.parametrize("locale", ["en-US", "it-IT"])
@pytest.mark.parametrize(
    ("error", "expected_kind", "expect_retry"),
    [
        (ModelUnavailableError("gpt-5", PRIVATE_CANARY), FailureKind.TRANSIENT, True),
        (ModelServerError("gpt-5", PRIVATE_CANARY), FailureKind.TRANSIENT, True),
        (
            UsageLimitExceeded(f"exceeded request_limit: {PRIVATE_CANARY}"),
            FailureKind.TRANSIENT,
            True,
        ),
        (
            UnexpectedModelBehavior(PRIVATE_CANARY, body=f'{{"echo": "{PRIVATE_CANARY}"}}'),
            FailureKind.TRANSIENT,
            True,
        ),
        (
            ContentFilterError(PRIVATE_CANARY, body=f'["{PRIVATE_CANARY}"]'),
            FailureKind.TRANSIENT,
            True,
        ),
        (
            ModelEmptyResponseError("gpt-5", PRIVATE_CANARY, body={"echo": PRIVATE_CANARY}),
            FailureKind.TRANSIENT,
            True,
        ),
        (ModelNotFoundError("openai:missing", PRIVATE_CANARY), FailureKind.SETUP, False),
    ],
)
def test_typed_pydantic_ai_errors_never_leak_raw_text(
    locale: str,
    error: Exception,
    expected_kind: FailureKind,
    expect_retry: bool,
) -> None:
    failure = classify(error, NOW, model="openai:gpt-5", locale=locale)
    notice = failure.notice()

    assert failure.kind is expected_kind
    assert PRIVATE_CANARY not in notice
    assert ("/retry" in notice) is expect_retry
    assert "/crisis" in notice


def test_notice_respects_retry_false_and_locale_override() -> None:
    failure = classify(ModelServerError("gpt-5", PRIVATE_CANARY), NOW, locale="en-US")

    no_retry = failure.notice(retry=False)
    italian = failure.notice(locale="it-IT")

    assert "/retry" not in no_retry
    assert "/crisis" in no_retry
    assert "Invia /retry" in italian
    assert "/crisis mostra i contatti di emergenza" in italian


def test_telegram_retries_the_failed_message_and_records_the_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    api = FakeBotApi(_update())
    model_calls: list[str] = []
    channel, store = _channel(tmp_path, model_calls, transport=api)
    queue = store.queue_telegram_output
    failed = False

    def failing_once(deliveries: list[TelegramDelivery], **kwargs: Any) -> bool:
        nonlocal failed
        if deliveries and not failed:
            failed = True
            raise OSError("disk full")
        return queue(deliveries, **kwargs)

    monkeypatch.setattr(store, "queue_telegram_output", failing_once)

    channel.process_update(_update())

    assert channel.session.failed_text == USER_TEXT
    assert _archived_user_messages(store) == []
    assert store.last_failure()["kind"] == "transient"  # type: ignore[index]
    assert "/retry" in api.delivered[-1][1]

    retry = _update()
    retry["update_id"] = 42
    retry["message"]["text"] = "/retry"
    channel.process_update(retry)

    assert channel.session.failed_text is None
    assert _archived_user_messages(store) == [USER_TEXT]

    nothing = _update()
    nothing["update_id"] = 43
    nothing["message"]["text"] = "/retry"
    channel.process_update(nothing)

    assert api.delivered[-1][1] == "Nothing to retry."


def _failing_model(message: str) -> FunctionModel:
    async def stream(_messages: list[Any], _info: Any):
        raise RuntimeError(message)
        yield ""  # pragma: no cover - makes this an async generator

    return FunctionModel(stream_function=stream)


def _failed_turn(tmp_path: Path) -> tuple[Any, MemoryStore]:
    channel, store = _channel(tmp_path, [], transport=FakeBotApi(_update()))
    channel.session.model = _failing_model("provider down")
    channel.process_update(_update())
    assert channel.session.failed_text == USER_TEXT
    return channel, store


def test_a_local_deletion_drops_the_failed_message(tmp_path: Path) -> None:
    channel, store = _failed_turn(tmp_path)

    store.delete_all()

    assert channel.session.failed_text is None


def test_end_drops_the_failed_message(tmp_path: Path) -> None:
    channel, _store = _failed_turn(tmp_path)

    channel.session.end()

    assert channel.session.failed_text is None


def test_a_configuration_reload_drops_the_failed_message(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    channel, store = _failed_turn(tmp_path)
    store.save_secret(TELEGRAM_SECRET, b"token-a")
    state = store.load_app_state()
    state.telegram_allowed_user_id = 42
    store.save_app_state(state)
    reloads: list[bool] = []

    def listen() -> None:
        if not reloads:
            reloads.append(True)
            raise _ConfigurationChanged
        raise KeyboardInterrupt

    monkeypatch.setattr(channel, "_listen", listen)
    monkeypatch.setattr("filo.telegram.TelegramBot", lambda token, *, transport=None: object())

    with pytest.raises(KeyboardInterrupt):
        channel.run()

    assert channel.session.failed_text is None


def test_ephemeral_failures_leave_no_trace_on_disk_or_in_the_log(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    disk = MemoryStore(tmp_path)
    state = disk.load_app_state()
    state.telegram_consent_version = CONSENT_VERSION
    disk.save_app_state(state)
    memory = MemoryStore(ephemeral=True)
    session = ChatSession(
        _failing_model("echo of a private message"),
        ProtocolPack.load(Path("protocols/transdiagnostic")),
        memory,
        "en-US",
        memory_mode=MemoryMode.EPHEMERAL,
        deletion_epoch=disk.telegram_output_epoch,
    )
    channel = TelegramChannel(
        TelegramBot("synthetic-token", transport=FakeBotApi(_update())),
        session,
        memory,
        42,
        configuration_store=disk,
    )

    channel.process_update(_update())

    assert disk.last_failure() is None
    log = capsys.readouterr().out
    assert "Model error (transient)" in log
    assert "private message" not in log
    assert session.failed_text == USER_TEXT


def test_infer_provider_ignores_non_alias_colon_tags_in_exception_model_name() -> None:
    err = ModelAuthenticationError("qwen3:8b", PRIVATE_CANARY)
    without_model = classify(err, NOW)
    assert "Qwen3" not in without_model.message
    assert PRIVATE_CANARY not in without_model.notice()

    with_ollama = classify(err, NOW, model="ollama:qwen3:8b")
    assert with_ollama.kind is FailureKind.LOGIN
    assert "Ollama" in with_ollama.message
    assert "Qwen3" not in with_ollama.message

    openrouter_err = ModelAuthenticationError("deepseek/deepseek-chat:free", PRIVATE_CANARY)
    with_openrouter = classify(openrouter_err, NOW, model="openrouter:deepseek/deepseek-chat:free")
    assert with_openrouter.kind is FailureKind.LOGIN
    assert "OpenRouter API key" in with_openrouter.message
    assert "ChatGPT" not in with_openrouter.message


@pytest.mark.parametrize(
    "body",
    [
        {
            "error": {
                "code": "unsupported_country_region_territory",
                "message": f"Country not supported ({PRIVATE_CANARY})",
            }
        },
        None,
    ],
)
def test_categorized_403_json_or_empty_body_without_auth_code_is_not_login(
    body: dict[str, Any] | None,
) -> None:
    error = ModelHTTPError.for_category(
        ModelAuthenticationError,
        status_code=403,
        model_name="gpt-5",
        body=body,
    )
    failure = classify(error, NOW, model="openai:gpt-5")

    assert failure.kind is FailureKind.TRANSIENT
    assert "refused" in failure.message
    assert "/retry" in failure.notice()
    assert PRIVATE_CANARY not in failure.notice()


@pytest.mark.parametrize("locale", ["en-US", "it-IT"])
@pytest.mark.parametrize(
    "reset_payload",
    [
        {"resets_at": NOW.timestamp() + 600},
        {"resets_in_seconds": 600},
    ],
)
def test_non_codex_quota_error_with_reset_time_never_mentions_chatgpt(
    locale: str, reset_payload: dict[str, float]
) -> None:
    error = ModelHTTPError.for_category(
        ModelQuotaExceededError,
        status_code=429,
        model_name="claude-fable-5-1",
        body={"error": {"type": "quota_exceeded", "message": PRIVATE_CANARY, **reset_payload}},
    )
    failure = classify(error, NOW, model="anthropic:claude-fable-5-1", locale=locale)

    assert failure.kind is FailureKind.USAGE_LIMIT
    assert "Anthropic" in failure.message
    assert "ChatGPT" not in failure.message
    assert PRIVATE_CANARY not in failure.notice()


@pytest.mark.parametrize("locale", ["en-US", "it-IT"])
def test_deepseek_provider_label_uses_canonical_casing(locale: str) -> None:
    auth_fail = classify(
        _http(401, {"error": {"message": PRIVATE_CANARY}}),
        NOW,
        model="deepseek:deepseek-chat",
        locale=locale,
    )
    quota_fail = classify(
        _http(402, {"error": {"message": PRIVATE_CANARY}}),
        NOW,
        model="deepseek:deepseek-chat",
        locale=locale,
    )

    assert auth_fail.kind is FailureKind.LOGIN
    assert "DeepSeek" in auth_fail.message
    assert "Deepseek" not in auth_fail.message
    assert quota_fail.kind is FailureKind.USAGE_LIMIT
    assert "DeepSeek" in quota_fail.message
    assert "Deepseek" not in quota_fail.message


def test_normalize_language_and_session_model_name_edge_cases() -> None:
    from types import SimpleNamespace

    assert normalize_language("it-IT") == "it"
    assert normalize_language("IT") == "it"
    assert normalize_language("en-US") == "en"
    assert normalize_language(None) == "en"
    assert PROVIDER_ALIASES["openai-codex"] == "codex"

    # Explicit configured_model on session wins over model object and fallback.
    assert (
        session_model_name(
            SimpleNamespace(
                configured_model="local:foo",
                model=SimpleNamespace(system="openai", model_name="foo"),
            ),
            "openai:gpt-5",
        )
        == "local:foo"
    )
    # String model on session is returned verbatim.
    assert (
        session_model_name(SimpleNamespace(model="codex:gpt-6.2-sol"), "openai:gpt-5")
        == "codex:gpt-6.2-sol"
    )
    # Colon tags (ollama / openrouter) keep system prefix.
    assert (
        session_model_name(
            SimpleNamespace(model=SimpleNamespace(system="ollama", model_name="qwen3:8b")),
            "openai:gpt-5",
        )
        == "ollama:qwen3:8b"
    )
    assert (
        session_model_name(
            SimpleNamespace(
                model=SimpleNamespace(system="openrouter", model_name="org/model:free")
            ),
            "openai:gpt-5",
        )
        == "openrouter:org/model:free"
    )
    # Matching local: configured_model preserves local: over OpenAI-compatible system.
    assert (
        session_model_name(
            SimpleNamespace(model=SimpleNamespace(system="openai", model_name="qwen3")),
            "local:qwen3",
        )
        == "local:qwen3"
    )
    # Already alias-prefixed model_name is not double-prefixed.
    assert (
        session_model_name(
            SimpleNamespace(model=SimpleNamespace(system="anthropic", model_name="anthropic:c5")),
        )
        == "anthropic:c5"
    )
    # Test/function models fall back to configured_model.
    assert (
        session_model_name(
            SimpleNamespace(model=SimpleNamespace(system="function", model_name="function:test")),
            "codex:gpt-6.2-sol",
        )
        == "codex:gpt-6.2-sol"
    )
    assert session_model_name(SimpleNamespace()) is None
