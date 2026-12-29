import errno
import json
import os
import stat
import sys
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx2
import pytest
from pydantic_ai import ModelRequest, ModelResponse, UserPromptPart
from pydantic_ai.embeddings import TestEmbeddingModel
from pydantic_ai.exceptions import ModelHTTPError
from pydantic_ai.messages import TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models import infer_model
from pydantic_ai.models.anthropic import AnthropicModel
from pydantic_ai.models.google import GoogleModel
from pydantic_ai.models.ollama import OllamaModel
from pydantic_ai.models.openai import OpenAIChatModel, OpenAIResponsesModel
from pydantic_ai.models.openrouter import OpenRouterModel

import filo.auth as auth
from filo._fs import is_owner_only, restrict_owner_only
from filo.chat import (
    MAX_CONTEXT_WINDOW_TOKENS,
    MAX_REQUEST_OUTPUT_TOKENS,
    ChatSession,
    TurnStreamEvent,
    TurnStreamKind,
    crisis_resources,
)
from filo.cli import (
    DEFAULT_CODEX_MODEL,
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_EMBEDDING_REPO,
    DEFAULT_EMBEDDING_REVISION,
    _chat,
    _chat_command,
    _conversation_model,
    _ensure_chat_consent,
    _local_endpoint_report,
    _local_model_names,
    _model_context_window,
    _ollama_endpoint_report,
    _pair_telegram_user,
    _permission_hygiene_report,
    _report_failure,
    _select_model,
    _setup,
    build_parser,
    main,
)
from filo.failures import FailureKind, SetupProblem, classify, session_model_name
from filo.memory import InterventionState, MemoryKind, MemoryMode, MemoryStore, UserReport
from filo.process_lock import exclusive_lock
from filo.protocol import ProtocolPack


def _mock_http_client(
    handler: Any,
) -> Any:
    transport = httpx2.MockTransport(handler)
    return lambda *, timeout=2.0, headers=None: httpx2.Client(
        timeout=httpx2.Timeout(timeout, connect=timeout),
        headers=headers,
        transport=transport,
        follow_redirects=False,
    )


def test_guided_setup_exposes_tier_labeled_providers_with_codex_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}

    def select(*_: object, **kwargs: object) -> object:
        captured.update(kwargs)
        return SimpleNamespace(ask=lambda: DEFAULT_CODEX_MODEL)

    monkeypatch.setattr("filo.cli.questionary.select", select)
    monkeypatch.setattr("filo.cli._local_model_names", list)

    assert _select_model() == DEFAULT_CODEX_MODEL
    choices = captured["choices"]
    assert isinstance(choices, list)
    values = [choice.value for choice in choices]
    titles = [choice.title for choice in choices]
    assert captured["default"] == DEFAULT_CODEX_MODEL
    assert values == [
        DEFAULT_CODEX_MODEL,
        "anthropic:claude-sonnet-5-6",
        "anthropic:claude-opus-5-6",
        "openai:gpt-6.2-sol",
        "google:gemini-4-carbon",
        "google:gemini-helium",
        "openrouter:anthropic/claude-sonnet-5-6",
        "deepseek:deepseek-chat",
        "ollama:",
    ]
    assert "Tier 1 (Evaluated Alpha)" in titles[0]
    assert all("Tier 2 (API key — unevaluated)" in title for title in titles[1:-1])
    assert "Tier 3 (Local — unevaluated)" in titles[-1]


def test_guided_setup_offers_a_reachable_local_server_before_chatgpt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}

    def select(*_: object, **kwargs: object) -> object:
        captured.update(kwargs)
        return SimpleNamespace(ask=lambda: "local:small")

    monkeypatch.setattr("filo.cli.questionary.select", select)
    monkeypatch.setattr("filo.cli._local_model_names", lambda: ["small", "large"])

    assert _select_model() == "local:small"
    choices = captured["choices"]
    assert isinstance(choices, list)
    assert [(choice.title, choice.value) for choice in choices[:3]] == [
        ("Tier 3 (Local — unevaluated) · Local server — small", "local:small"),
        ("Tier 3 (Local — unevaluated) · Local server — large", "local:large"),
        ("Tier 1 (Evaluated Alpha) · ChatGPT Plus/Pro — GPT-6.2 Sol", DEFAULT_CODEX_MODEL),
    ]
    assert captured["default"] == "local:small"


def test_guided_setup_prompts_for_custom_ollama_model_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("filo.cli._local_model_names", list)
    monkeypatch.setattr(
        "filo.cli.questionary.select",
        lambda *_, **__: SimpleNamespace(ask=lambda: "ollama:"),
    )
    monkeypatch.setattr(
        "filo.cli.questionary.text",
        lambda *_, **__: SimpleNamespace(ask=lambda: "qwen3:8b"),
    )

    assert _select_model() == "ollama:qwen3:8b"


def test_local_model_names_reads_the_openai_compatible_catalogue_with_auth_header(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requested: list[tuple[str, str | None]] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        requested.append((str(request.url), request.headers.get("authorization")))
        return httpx2.Response(
            200,
            json={"data": [{"id": "small"}, {"id": ""}, {"no_id": True}]},
        )

    monkeypatch.setenv("FILO_LOCAL_BASE_URL", "https://example.invalid/v1/")
    monkeypatch.setenv("FILO_LOCAL_API_KEY", "local-secret-token")
    monkeypatch.setattr("filo.cli._http_client", _mock_http_client(handler))

    assert _local_model_names() == ["small"]
    assert requested == [("https://example.invalid/v1/models", "Bearer local-secret-token")]


def test_local_model_names_is_empty_when_the_server_is_unreachable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ConnectError("unreachable", request=request)

    monkeypatch.setattr("filo.cli._http_client", _mock_http_client(handler))

    assert _local_model_names() == []


def test_local_endpoint_report_names_the_local_network_block(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ConnectError("No route to host", request=request) from OSError(
            errno.EHOSTUNREACH, "No route to host"
        )

    monkeypatch.setenv("FILO_LOCAL_BASE_URL", "http://rig.invalid:8080/v1")
    monkeypatch.delenv("FILO_LOCAL_API_KEY", raising=False)
    monkeypatch.setattr("filo.cli._http_client", _mock_http_client(handler))

    report = _local_endpoint_report()

    assert "no route to host" in report
    assert "local network permission" in report


def test_local_endpoint_report_separates_other_failures(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ConnectError("Connection refused", request=request) from OSError(
            errno.ECONNREFUSED, "Connection refused"
        )

    monkeypatch.delenv("FILO_LOCAL_API_KEY", raising=False)
    monkeypatch.setattr("filo.cli._http_client", _mock_http_client(handler))

    report = _local_endpoint_report()

    assert "local network permission" not in report
    assert "ConnectError" in report


def test_local_conversation_model_omits_reasoning_effort_by_default_and_sets_max_tokens(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FILO_LOCAL_BASE_URL", "https://example.invalid/v1")
    monkeypatch.delenv("FILO_LOCAL_API_KEY", raising=False)
    monkeypatch.delenv("FILO_LOCAL_REASONING_EFFORT", raising=False)

    model = _conversation_model(MemoryStore(tmp_path), "local:qwen")

    assert isinstance(model, OpenAIChatModel)
    assert model.model_name == "qwen"
    assert model.base_url == "https://example.invalid/v1/"
    assert model.settings == {"max_tokens": MAX_REQUEST_OUTPUT_TOKENS}
    assert "openai_reasoning_effort" not in model.settings


def test_local_conversation_model_honors_explicit_reasoning_effort_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FILO_LOCAL_BASE_URL", "http://localhost:8080/v1")
    monkeypatch.setenv("FILO_LOCAL_REASONING_EFFORT", "high")
    monkeypatch.delenv("FILO_LOCAL_API_KEY", raising=False)

    model = _conversation_model(MemoryStore(tmp_path), "local:qwen")

    assert isinstance(model, OpenAIChatModel)
    assert model.settings == {
        "max_tokens": MAX_REQUEST_OUTPUT_TOKENS,
        "openai_reasoning_effort": "high",
    }


@pytest.mark.parametrize("saved_locale", [None, "en-US", "it-IT"])
def test_setup_defaults_to_english_and_preserves_an_explicit_language(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, saved_locale: str | None
) -> None:
    store = MemoryStore(tmp_path)
    state = store.load_app_state()
    state.default_locale = saved_locale
    store.save_app_state(state)
    expected_locale = saved_locale or "en-US"
    answers = iter([DEFAULT_CODEX_MODEL, expected_locale, "128000", False, False])
    monkeypatch.setattr("filo.cli._ask", lambda _: next(answers))
    monkeypatch.setattr("filo.cli._local_model_names", list)
    language_choices: list[str] = []

    def select(message: str, **kwargs: Any) -> object:
        choices = kwargs["choices"]
        default = kwargs.get("default")
        if default is not None:
            assert any(
                choice is default or getattr(choice, "value", choice) == default
                for choice in choices
            )
        if message == "Conversation language":
            language_choices.extend(choice.value for choice in choices)
            assert default == expected_locale
        return SimpleNamespace(message=message, kwargs=kwargs)

    monkeypatch.setattr("filo.cli.questionary.select", select)
    monkeypatch.setattr(
        "filo.cli.questionary.text",
        lambda message, **kwargs: SimpleNamespace(message=message, kwargs=kwargs),
    )

    assert _setup(store, SimpleNamespace()) == 0
    assert language_choices == ["en-US", "it-IT"]
    assert store.load_app_state().default_locale == expected_locale


def test_chat_consent_discloses_scope_fallibility_and_data_flow(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: object
) -> None:
    store = MemoryStore(tmp_path)
    state = store.load_app_state()
    state.consent_version = "alpha-1"
    store.save_app_state(state)
    monkeypatch.setattr("builtins.input", lambda _: "I UNDERSTAND")

    assert _ensure_chat_consent(store, "it-IT")

    output = capsys.readouterr().out  # type: ignore[attr-defined]
    assert "Filo is experimental AI" in output
    assert crisis_resources("it-IT") in output
    assert "at least 18" in output
    assert "output can be wrong" in output
    assert "separate bounded case-data envelope" in output
    assert store.load_app_state().consent_version == "alpha-4"


def test_openai_responses_storage_is_disabled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")

    model = _conversation_model(MemoryStore(tmp_path), "openai:gpt-5.6-sol")

    assert isinstance(model, OpenAIResponsesModel)
    assert model.settings["openai_store"] is False


def test_openai_gpt_6_2_sol_keeps_encrypted_reasoning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")

    model = _conversation_model(MemoryStore(tmp_path), "openai:gpt-6.2-sol")

    assert isinstance(model, OpenAIResponsesModel)
    assert model.profile.get("openai_supports_reasoning") is True
    assert model.profile.get("openai_supports_encrypted_reasoning_content") is True


def test_anthropic_requests_stay_within_the_output_reserve(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")

    model = _conversation_model(MemoryStore(tmp_path), "anthropic:claude-sonnet-5-5")

    assert isinstance(model, AnthropicModel)
    assert model.settings["max_tokens"] == MAX_REQUEST_OUTPUT_TOKENS


def test_google_model_builds_offline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # google-genai 3.x moved to httpx2; confirm the Google provider still builds offline.
    monkeypatch.setenv("GOOGLE_API_KEY", "test-key")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    model = infer_model(_conversation_model(MemoryStore(tmp_path), "google:gemini-helium"))

    assert isinstance(model, GoogleModel)


def test_hugging_face_telemetry_is_disabled() -> None:
    assert os.environ["HF_HUB_DISABLE_TELEMETRY"] == "1"
    assert os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] == "1"
    assert os.environ["PYDANTIC_AI_NO_BANNER"] == "1"


def test_embedding_model_commands_manage_only_the_model_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: object
) -> None:
    snapshot = tmp_path / "snapshot"
    revision = SimpleNamespace(
        commit_hash=DEFAULT_EMBEDDING_REVISION,
        refs={"main"},
        last_modified=1,
        snapshot_path=snapshot,
        size_on_disk=1024,
    )
    model = SimpleNamespace(
        repo_type="model",
        repo_id=DEFAULT_EMBEDDING_REPO,
        repo_path=tmp_path / "cache" / "model",
        size_on_disk=1024,
        revisions=[revision],
    )

    class Strategy:
        expected_freed_size_str = "1.0 KB"
        executed = False

        def execute(self) -> None:
            self.executed = True

    strategy = Strategy()
    cache = SimpleNamespace(
        delete_revisions=lambda *revisions: (
            strategy if revisions == (DEFAULT_EMBEDDING_REVISION,) else None
        )
    )
    monkeypatch.setattr("filo.cli._embedding_cache_info", lambda: (cache, model, []))

    prefix = ["--data-dir", str(tmp_path), "memory", "model"]
    assert main([*prefix, "status"]) == 0
    assert main([*prefix, "remove", "--yes"]) == 0

    output = capsys.readouterr().out  # type: ignore[attr-defined]
    assert "Status: installed" in output
    assert DEFAULT_EMBEDDING_REVISION in output
    assert "Encrypted memory data was not changed" in output
    assert strategy.executed
    assert not (tmp_path / "filo.db").exists()


def test_embedding_model_verify_checks_checksums_and_local_inference(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: object
) -> None:
    revision = SimpleNamespace(
        commit_hash=DEFAULT_EMBEDDING_REVISION,
        refs={"main"},
        last_modified=1,
        snapshot_path=tmp_path / "snapshot",
        size_on_disk=1024,
    )
    model = SimpleNamespace(revisions=[revision])
    result = SimpleNamespace(mismatches=[], checked_count=11)
    monkeypatch.setattr(
        "filo.cli._embedding_cache_info",
        lambda: (SimpleNamespace(), model, []),
    )
    monkeypatch.setattr(
        "filo.cli.HfApi",
        lambda: SimpleNamespace(verify_repo_checksums=lambda *args, **kwargs: result),
    )
    inferred_models: list[object] = []
    monkeypatch.setattr(
        "filo.cli._verify_embedding_inference",
        lambda embedder: inferred_models.append(embedder) or 1024,
    )

    assert main(["memory", "model", "verify"]) == 0

    assert len(inferred_models) == 1
    assert "11 files, 1024 dimensions" in capsys.readouterr().out  # type: ignore[attr-defined]


def test_embedding_model_install_uses_setup_smoke_test(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: object
) -> None:
    prepared: list[bool] = []
    store = MemoryStore(tmp_path)
    state = store.load_app_state()
    state.embedding_model = "old:model"
    store.save_app_state(state)
    monkeypatch.setattr(
        "filo.cli._prepare_semantic_memory",
        lambda: prepared.append(True) or True,
    )
    monkeypatch.setattr("filo.cli._print_embedding_model_status", lambda: True)

    assert main(["--data-dir", str(tmp_path), "memory", "model", "install"]) == 0

    assert prepared == [True]
    assert MemoryStore(tmp_path).load_app_state().embedding_model == DEFAULT_EMBEDDING_MODEL
    assert "configuration updated" in capsys.readouterr().out  # type: ignore[attr-defined]


def test_memory_commands_expose_and_correct_structured_memory(
    tmp_path: Path, capsys: object
) -> None:
    store = MemoryStore(tmp_path)
    session = store.start_session()
    message_id = store.save_turn(session, "I avoid calls", "What happens?", [])
    evidence = store.add_user_reports(
        [
            UserReport(
                kind=MemoryKind.PATTERN,
                content="I avoid calls",
                evidence_quote="I avoid calls",
            )
        ],
        message_id,
        "I avoid calls",
    )[0]
    item = store.add_hypothesis(
        "Calls trigger anxiety",
        linked_claim_ids=[evidence.id],
        evidence_message_ids=[message_id],
    )

    assert (
        main(
            [
                "--data-dir",
                str(tmp_path),
                "memory",
                "review",
                item.id,
                "fits",
                "That fits",
            ]
        )
        == 0
    )
    assert (
        main(
            [
                "--data-dir",
                str(tmp_path),
                "memory",
                "correct",
                item.id,
                "Some calls trigger anxiety",
            ]
        )
        == 2
    )
    assert (
        main(
            [
                "--data-dir",
                str(tmp_path),
                "memory",
                "correct",
                evidence.id,
                "I avoid most calls",
            ]
        )
        == 0
    )
    assert main(["--data-dir", str(tmp_path), "memory", "show"]) == 0

    output = capsys.readouterr().out  # type: ignore[attr-defined]
    assert "cannot become a user statement" in output
    assert "I avoid most calls" in output
    assert "user_statement" in output
    assert "Calls trigger anxiety" in output


def test_privacy_mode_and_retention_commands_persist_configuration(
    tmp_path: Path, capsys: object
) -> None:
    assert (
        main(
            [
                "--data-dir",
                str(tmp_path),
                "privacy",
                "set-default",
                "transcript-only",
            ]
        )
        == 0
    )
    assert (
        main(
            [
                "--data-dir",
                str(tmp_path),
                "retention",
                "set",
                "--raw-message-days",
                "30",
                "--stale-hypothesis-days",
                "180",
            ]
        )
        == 0
    )
    state = MemoryStore(tmp_path).load_app_state()
    assert state.default_memory_mode.value == "transcript_only"
    assert state.retention_policy.raw_message_days == 30
    assert state.retention_policy.stale_hypothesis_days == 180
    assert main(["--data-dir", str(tmp_path), "privacy", "show"]) == 0
    assert "Changing mode does not delete" in capsys.readouterr().out  # type: ignore[attr-defined]


def test_unknown_store_schema_is_reported_without_modification(
    tmp_path: Path, capsys: object
) -> None:
    store = MemoryStore(tmp_path)
    store._write_state("schema_version", b"2")
    assert main(["--data-dir", str(tmp_path), "memory", "show"]) == 2
    assert "unknown or newer schema" in capsys.readouterr().out  # type: ignore[attr-defined]


def test_interactive_command_and_output_stay_out_of_transcript(
    tmp_path: Path, capsys: object
) -> None:
    store = MemoryStore(tmp_path)
    session = store.start_session()
    message_id = store.save_turn(session, "Original user turn.", "Original reply.", [])
    store.add_user_reports(
        [
            UserReport(
                kind=MemoryKind.PATTERN,
                content="Rendered command output.",
                evidence_quote="Rendered command output.",
            )
        ],
        message_id,
        "Rendered command output.",
    )
    before = store.session_transcript(session.id)

    assert _chat_command("/memory", SimpleNamespace(), store) is True  # type: ignore[arg-type]

    output = capsys.readouterr().out  # type: ignore[attr-defined]
    assert "Rendered command output." in output
    assert store.session_transcript(session.id) == before
    assert "Rendered command output." not in before


def test_crisis_command_shows_static_resources_after_a_model_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: object
) -> None:
    store = MemoryStore(tmp_path)
    state = store.load_app_state()
    state.consent_version = "alpha-4"
    store.save_app_state(state)
    inputs = iter(["I am not safe tonight.", "/crisis", "/quit"])
    monkeypatch.setattr("builtins.input", lambda _: next(inputs))
    calls: list[str] = []

    def respond(text: str, *, on_event: object) -> SimpleNamespace:
        calls.append(text)
        raise RuntimeError("provider unavailable")

    session = SimpleNamespace(respond=respond, locale="it-IT", memory_mode=MemoryMode.STANDARD)

    assert _chat(session, store) == 0  # type: ignore[arg-type]

    output = capsys.readouterr().out  # type: ignore[attr-defined]
    assert calls == ["I am not safe tonight."]
    assert output.index("/crisis mostra i contatti di emergenza") < output.index("112")
    assert crisis_resources("it-IT") in output
    assert "1522" in output
    assert store.list_sessions() == []


def test_crisis_text_is_localized_and_covers_both_regions() -> None:
    english = crisis_resources("en-US")
    italian = crisis_resources("it-IT")

    assert english != italian
    assert crisis_resources("fr-FR") == english
    for text in (english, italian):
        for resource in (
            "112",
            "911",
            "988",
            "chat.988lifeline.org",
            "1-800-222-1222",
            "1-800-799-7233",
            "88788",
            "1522",
            "02 2327 2327",
        ):
            assert resource in text
    assert "cannot monitor you" in english
    assert "non può tenerti d'occhio" in italian


def test_interactive_chat_prints_tool_input_and_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: object
) -> None:
    store = MemoryStore(tmp_path)
    state = store.load_app_state()
    state.consent_version = "alpha-4"
    store.save_app_state(state)
    inputs = iter(["First message.", "/debug on", "Please remember this.", "/debug off", "/quit"])
    monkeypatch.setattr("builtins.input", lambda _: next(inputs))

    def respond(_: str, *, on_event: object) -> SimpleNamespace:
        on_event(  # type: ignore[operator]
            TurnStreamEvent(
                TurnStreamKind.TOOL_INPUT,
                'TOOL INPUT · record_user_reports\n{"content": "detail"}',
            )
        )
        on_event(  # type: ignore[operator]
            TurnStreamEvent(
                TurnStreamKind.TOOL_OUTPUT,
                'TOOL OUTPUT · record_user_reports · success\n{"staged": 1}',
            )
        )
        on_event(  # type: ignore[operator]
            TurnStreamEvent(TurnStreamKind.REPLY, "Done.")
        )
        return SimpleNamespace(text="Done.", notice=None, tool_trace=None)

    session = SimpleNamespace(respond=respond, locale="en-US")

    assert _chat(session, store) == 0  # type: ignore[arg-type]

    output = capsys.readouterr().out  # type: ignore[attr-defined]
    # First turn ran with debug off, second with debug on -> tool trace printed exactly once.
    assert output.count("TOOL INPUT · record_user_reports") == 1
    assert '"content": "detail"' in output
    assert output.count("TOOL OUTPUT · record_user_reports · success") == 1
    assert output.index("filo> Done.") < output.index("Debug mode is on.")
    assert output.index("TOOL INPUT") < output.rindex("filo> Done.")
    assert "Debug mode is off." in output


def test_plain_chat_does_not_persist_rejected_draft_in_redirected_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: object
) -> None:
    store = MemoryStore(tmp_path)
    state = store.load_app_state()
    state.consent_version = "alpha-4"
    store.save_app_state(state)
    inputs = iter(["Please answer.", "/quit"])
    monkeypatch.setattr("builtins.input", lambda _: next(inputs))

    def respond(_: str, *, on_event: object) -> SimpleNamespace:
        on_event(TurnStreamEvent(TurnStreamKind.REPLY, "rejected draft"))  # type: ignore[operator]
        on_event(TurnStreamEvent(TurnStreamKind.REPLY, "Validated reply."))  # type: ignore[operator]
        return SimpleNamespace(text="Validated reply.", notice=None)

    session = SimpleNamespace(respond=respond, locale="en-US")
    assert _chat(session, store) == 0  # type: ignore[arg-type]

    output = capsys.readouterr().out  # type: ignore[attr-defined]
    assert "rejected draft" not in output
    assert output.count("filo> Validated reply.") == 1


def test_plain_chat_retries_the_failed_message(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: object
) -> None:
    store = MemoryStore(tmp_path)
    state = store.load_app_state()
    state.consent_version = "alpha-4"
    store.save_app_state(state)
    inputs = iter(["/retry", "Busy week.", "/retry", "/quit"])
    monkeypatch.setattr("builtins.input", lambda _: next(inputs))
    received: list[str] = []

    def respond(text: str, *, on_event: object) -> SimpleNamespace:
        received.append(text)
        if len(received) == 1:
            session.failed_text = text
            raise auth.LoginRequired("Not logged in.")
        session.failed_text = None
        return SimpleNamespace(text=f"Reply to {text}", notice=None)

    session = SimpleNamespace(
        respond=respond,
        locale="en-US",
        failed_text=None,
        memory_mode=MemoryMode.STANDARD,
    )
    assert _chat(session, store) == 0  # type: ignore[arg-type]

    output = capsys.readouterr().out  # type: ignore[attr-defined]
    assert received == ["Busy week.", "Busy week."]
    assert output.count("Nothing to retry.") == 1
    assert "filo auth login" in output
    assert "filo> Reply to Busy week." in output
    assert store.last_failure()["kind"] == "login"  # type: ignore[index]


def test_plain_chat_replaces_draft_in_interactive_terminal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = MemoryStore(tmp_path)
    state = store.load_app_state()
    state.consent_version = "alpha-4"
    store.save_app_state(state)
    inputs = iter(["Please answer.", "/quit"])
    monkeypatch.setattr("builtins.input", lambda _: next(inputs))
    updates: list[str] = []

    class FakeConsole:
        is_terminal = True

        def print(self, _: str) -> None:
            pass

    class FakeLive:
        def __init__(self, _: str, *, console: object, **_kwargs: object) -> None:
            self.console = console

        def start(self) -> None:
            pass

        def stop(self) -> None:
            pass

        def update(self, text: str, *, refresh: bool) -> None:
            assert refresh
            updates.append(text)

    def respond(_: str, *, on_event: object) -> SimpleNamespace:
        on_event(TurnStreamEvent(TurnStreamKind.REPLY, "rejected draft"))  # type: ignore[operator]
        on_event(TurnStreamEvent(TurnStreamKind.REPLY, "Validated reply."))  # type: ignore[operator]
        return SimpleNamespace(text="Validated reply.", notice=None)

    monkeypatch.setattr("filo.cli.Console", FakeConsole)
    monkeypatch.setattr("filo.cli.Live", FakeLive)

    session = SimpleNamespace(respond=respond, locale="en-US")
    assert _chat(session, store) == 0  # type: ignore[arg-type]
    assert updates == ["filo> rejected draft", "filo> Validated reply."]


def test_export_outputs_all_user_owned_layers(tmp_path: Path, capsys: object) -> None:
    store = MemoryStore(tmp_path)
    session = store.start_session()
    store.save_turn(
        session,
        "Busy month",
        "What made it busy?",
        [
            ModelRequest(parts=[UserPromptPart(content="Busy month")]),
            ModelResponse(
                parts=[
                    ToolCallPart(
                        "record_user_reports",
                        {"content": "Busy month"},
                        tool_call_id="record",
                    )
                ]
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        "record_user_reports",
                        {"staged": 1},
                        tool_call_id="record",
                    )
                ]
            ),
            ModelResponse(parts=[TextPart(content="What made it busy?")]),
        ],
    )

    assert main(["--data-dir", str(tmp_path), "export"]) == 0

    exported = json.loads(capsys.readouterr().out.splitlines()[-1])  # type: ignore[attr-defined]
    assert exported["messages"][0]["content"] == "Busy month"
    assert exported["sessions"][0]["id"] == session.id
    assert exported["messages"][1]["tool_exchanges"] == [
        {
            "direction": "input",
            "tool_name": "record_user_reports",
            "content": {"content": "Busy month"},
        },
        {
            "direction": "output",
            "tool_name": "record_user_reports",
            "content": {"staged": 1},
            "outcome": "success",
        },
    ]
    assert "case_formulation" in exported
    assert "interventions" in exported


def test_doctor_does_not_create_memory(tmp_path: Path) -> None:
    data_dir = tmp_path / "not-created"

    assert main(["--data-dir", str(data_dir), "doctor"]) == 0
    assert not data_dir.exists()


def test_doctor_reports_login_service_and_last_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: object
) -> None:
    store = _paired_telegram(tmp_path)
    auth.save_credential(
        store,
        auth.CodexCredential(
            access_token="synthetic-access",
            refresh_token="synthetic-refresh",
            expires_at=int(datetime.now(UTC).timestamp()) - 60,
            account_id="account",
        ),
    )
    store.record_failure("usage_limit", "ModelHTTPError")
    monkeypatch.setattr(
        "filo.cli.telegram_service.status",
        lambda: SimpleNamespace(installed=True, running=False, detail=""),
    )

    assert main(["--data-dir", str(tmp_path), "doctor"]) == 0

    output = capsys.readouterr().out  # type: ignore[attr-defined]
    assert "ChatGPT login: access token expired at" in output
    assert "refreshes on the next request" in output
    assert "Telegram service: installed but not running" in output
    assert "Last failed turn: usage_limit (ModelHTTPError) at" in output
    assert "synthetic-access" not in output


def test_doctor_without_login_or_failures(tmp_path: Path, capsys: object) -> None:
    MemoryStore(tmp_path)

    assert main(["--data-dir", str(tmp_path), "doctor"]) == 0

    output = capsys.readouterr().out  # type: ignore[attr-defined]
    assert "ChatGPT login: not logged in" in output
    assert "Last failed turn: none recorded" in output
    assert "Telegram service" not in output


def test_context_window_override_is_bounded() -> None:
    parsed = build_parser().parse_args(
        ["chat", "--model", "test:model", "--context-window-tokens", "128000"]
    )

    assert parsed.context_window_tokens == 128_000
    with pytest.raises(SystemExit):
        build_parser().parse_args(
            ["chat", "--model", "test:model", "--context-window-tokens", "128001"]
        )


def test_ollama_context_window_is_detected_and_capped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        if request.url.path == "/api/ps":
            return httpx2.Response(200, json={"models": []})
        assert request.url.path == "/api/show"
        return httpx2.Response(200, json={"model_info": {"model.context_length": 262_144}})

    monkeypatch.delenv("OLLAMA_BASE_URL", raising=False)
    monkeypatch.setattr("filo.cli._http_client", _mock_http_client(handler))

    assert _model_context_window("ollama:test") == 128_000


def test_ollama_conversation_preserves_custom_base_url_and_sets_default_when_unset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = MemoryStore(tmp_path)
    state = store.load_app_state()
    state.default_model = "ollama:test"
    state.default_context_window_tokens = 32_000
    state.default_locale = "en-US"
    state.embedding_model = DEFAULT_EMBEDDING_MODEL
    state.consent_version = "alpha-2"
    store.save_app_state(state)
    captured_models: list[object] = []
    monkeypatch.setattr("filo.cli._default_embedder", lambda **_: object())
    monkeypatch.setattr(
        "filo.cli.ChatSession",
        lambda model, *_args, **_kwargs: captured_models.append(model) or object(),
    )
    monkeypatch.setattr("filo.cli._chat", lambda *_: 0)

    # Explicit valid OLLAMA_BASE_URL is preserved (no longer clobbered to localhost).
    monkeypatch.setenv("OLLAMA_BASE_URL", "https://ollama.example.invalid/v1")
    assert main(["--data-dir", str(tmp_path), "chat", "--plain"]) == 0
    assert os.environ["OLLAMA_BASE_URL"] == "https://ollama.example.invalid/v1"
    assert isinstance(captured_models[-1], OllamaModel)
    assert captured_models[-1].base_url == "https://ollama.example.invalid/v1/"
    assert captured_models[-1].settings["max_tokens"] == MAX_REQUEST_OUTPUT_TOKENS

    # When unset, OllamaModel uses the loopback default without mutating os.environ.
    monkeypatch.delenv("OLLAMA_BASE_URL", raising=False)
    assert main(["--data-dir", str(tmp_path), "chat", "--plain"]) == 0
    assert "OLLAMA_BASE_URL" not in os.environ
    assert isinstance(captured_models[-1], OllamaModel)
    assert captured_models[-1].base_url == "http://localhost:11434/v1/"


def test_context_override_cannot_exceed_saved_model_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = MemoryStore(tmp_path)
    state = store.load_app_state()
    state.default_model = "test:model"
    state.default_context_window_tokens = 32_000
    state.default_locale = "en-US"
    state.embedding_model = DEFAULT_EMBEDDING_MODEL
    store.save_app_state(state)
    captured: dict[str, int] = {}

    def chat_session(*args: object, context_window_tokens: int, **kwargs: object) -> object:
        captured["context_window_tokens"] = context_window_tokens
        return object()

    monkeypatch.setattr("filo.cli._default_embedder", lambda **_: object())
    monkeypatch.setattr("filo.cli.ChatSession", chat_session)
    monkeypatch.setattr("filo.cli._chat", lambda *_: 0)

    assert (
        main(
            [
                "--data-dir",
                str(tmp_path),
                "chat",
                "--context-window-tokens",
                "64000",
            ]
        )
        == 0
    )
    assert captured["context_window_tokens"] == 32_000


def test_tui_preloads_embedding_model_before_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = MemoryStore(tmp_path)
    state = store.load_app_state()
    state.default_model = "test:model"
    state.embedding_model = DEFAULT_EMBEDDING_MODEL
    state.consent_version = "alpha-2"
    store.save_app_state(state)
    embedder = object()
    verified: list[object] = []

    monkeypatch.setattr("filo.cli._uses_tui", lambda _: True)
    monkeypatch.setattr("filo.cli._default_embedder", lambda **_: embedder)
    monkeypatch.setattr(
        "filo.cli._verify_embedding_inference",
        lambda value: verified.append(value) or 1024,
    )
    monkeypatch.setattr("filo.cli.ChatSession", lambda *_args, **_kwargs: object())
    monkeypatch.setattr("filo.cli._chat_tui", lambda *_: 0)

    assert main(["--data-dir", str(tmp_path), "chat"]) == 0
    assert verified == [embedder]


def test_telegram_service_install_uses_saved_configuration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: object
) -> None:
    store = MemoryStore(tmp_path)
    state = store.load_app_state()
    state.default_model = "test:model"
    state.default_locale = "en-US"
    state.embedding_model = DEFAULT_EMBEDDING_MODEL
    state.telegram_allowed_user_id = 42
    store.save_secret("telegram_bot_token", b"secret")
    store.save_app_state(state)
    captured: list[tuple[list[str], Path, dict[str, str]]] = []
    monkeypatch.setattr(
        "filo.cli.telegram_service.install",
        lambda command, data_dir, environment: (
            captured.append((command, data_dir, environment)) or tmp_path / "service.plist"
        ),
    )
    monkeypatch.setenv("FILO_LOCAL_BASE_URL", "http://rig.invalid:8080/v1")
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://ollama.invalid:11434/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "must-not-leak")
    monkeypatch.setenv("FILO_LOCAL_API_KEY", "must-not-leak-local")
    monkeypatch.setattr("filo.cli.sys.argv", [str(tmp_path / "filo")])
    (tmp_path / "filo").write_text("#!/bin/sh\n")
    (tmp_path / "filo").chmod(0o755)

    assert main(["--data-dir", str(tmp_path), "telegram-service", "install"]) == 0

    command, data_dir, environment = captured[0]
    assert command[0] == str((tmp_path / "filo").resolve())
    assert command[-1] == "telegram"
    assert command[1:3] == ["--data-dir", str(tmp_path.resolve())]
    assert data_dir == tmp_path.resolve()
    assert environment == {
        "FILO_LOCAL_BASE_URL": "http://rig.invalid:8080/v1",
        "OLLAMA_BASE_URL": "http://ollama.invalid:11434/v1",
        "PYTHONUNBUFFERED": "1",
    }
    assert "installed and started" in capsys.readouterr().out  # type: ignore[attr-defined]


def test_telegram_service_install_finds_windows_launcher(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = MemoryStore(tmp_path)
    state = store.load_app_state()
    state.default_model = "test:model"
    state.default_locale = "en-US"
    state.embedding_model = DEFAULT_EMBEDDING_MODEL
    state.telegram_allowed_user_id = 42
    store.save_secret("telegram_bot_token", b"secret")
    store.save_app_state(state)
    captured: list[list[str]] = []
    monkeypatch.setattr(
        "filo.cli.telegram_service.install",
        lambda command, _data_dir, environment: captured.append(command) or "native service",
    )
    # The uv and pip launchers on Windows set argv[0] to the script path without `.exe`.
    monkeypatch.setattr("filo.cli.sys.argv", [str(tmp_path / "filo")])
    (tmp_path / "filo.exe").write_bytes(b"MZ")
    (tmp_path / "filo.exe").chmod(0o755)

    assert main(["--data-dir", str(tmp_path), "telegram-service", "install"]) == 0

    assert captured[0][0] == str((tmp_path / "filo.exe").resolve())


def test_telegram_service_status_does_not_create_memory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: object
) -> None:
    monkeypatch.setattr(
        "filo.cli.telegram_service.status",
        lambda: SimpleNamespace(installed=False, running=False, detail=""),
    )

    assert main(["--data-dir", str(tmp_path), "telegram-service", "status"]) == 1

    assert not (tmp_path / "filo.db").exists()
    assert "Installed: no" in capsys.readouterr().out  # type: ignore[attr-defined]


def test_semantic_memory_is_mandatory_for_conversation_commands(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    configured_models: list[str | None] = []

    def memory_store(directory: Path, *, embedding_model: str | None = None) -> MemoryStore:
        configured_models.append(embedding_model)
        return MemoryStore(directory)

    monkeypatch.setattr("filo.cli.MemoryStore", memory_store)

    assert main(["--data-dir", str(tmp_path), "telegram", "--model", "test"]) == 2
    assert configured_models == [None]
    with pytest.raises(SystemExit):
        build_parser().parse_args(["chat", "--model", "test", "--no-semantic-memory"])


def test_telegram_fails_closed_without_channel_credentials(
    tmp_path: Path, monkeypatch: object, capsys: object
) -> None:
    store = MemoryStore(tmp_path)
    state = store.load_app_state()
    state.default_model = "test"
    state.default_locale = "en-US"
    state.embedding_model = DEFAULT_EMBEDDING_MODEL
    store.save_app_state(state)
    monkeypatch.setattr(  # type: ignore[attr-defined]
        "filo.cli._default_embedder", lambda **_: object()
    )
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)  # type: ignore[attr-defined]
    monkeypatch.delenv("TELEGRAM_ALLOWED_USER_ID", raising=False)  # type: ignore[attr-defined]

    assert main(["--data-dir", str(tmp_path), "telegram", "--model", "test"]) == 2
    assert "Run `filo setup`" in capsys.readouterr().out  # type: ignore[attr-defined]


def _paired_telegram(path: Path) -> MemoryStore:
    store = MemoryStore(path)
    store.save_secret("telegram_bot_token", b"synthetic-token")
    state = store.load_app_state()
    state.telegram_allowed_user_id = 42
    store.save_app_state(state)
    return store


def test_a_second_telegram_listener_exits_with_a_clear_message(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: object
) -> None:
    _paired_telegram(tmp_path)
    monkeypatch.setattr("filo.cli._conversation", lambda *_: pytest.fail("must not start"))

    with exclusive_lock(tmp_path / "telegram-poller.lock"):
        assert main(["--data-dir", str(tmp_path), "telegram"]) == 2

    assert "already running" in capsys.readouterr().out  # type: ignore[attr-defined]


def test_telegram_listener_starts_despite_missing_setup_and_reports_it_per_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _paired_telegram(tmp_path)  # no login, no default model, no semantic memory
    channels: list[Any] = []
    monkeypatch.setattr("filo.cli.TelegramChannel.run", lambda channel: channels.append(channel))

    assert main(["--data-dir", str(tmp_path), "telegram"]) == 0

    (channel,) = channels
    assert channel.session.model.model_name == DEFAULT_CODEX_MODEL.removeprefix("codex:")
    with pytest.raises(SetupProblem, match="filo setup"):
        channel.store._embedder.embed_query_sync("work calls")

    # Once setup is complete, the same running listener embeds without a restart.
    store = MemoryStore(tmp_path)
    state = store.load_app_state()
    state.embedding_model = DEFAULT_EMBEDDING_MODEL
    store.save_app_state(state)

    def not_installed(*_: Any, **__: Any) -> str:
        raise OSError("not in the local cache")

    monkeypatch.setattr("filo.cli.snapshot_download", not_installed)
    with pytest.raises(SetupProblem, match="filo memory model install"):
        channel.store._embedder.embed_query_sync("work calls")
    # The installed model comes back from Embedder as a name, as the real one does.
    monkeypatch.setattr("filo.cli.snapshot_download", lambda *_, **__: "/cache/qwen")
    monkeypatch.setattr(
        "filo.cli.infer_embedding_model",
        lambda name: (
            TestEmbeddingModel(dimensions=8)
            if name == "sentence-transformers:/cache/qwen"
            else pytest.fail(name)
        ),
    )
    assert len(channel.store._embedder.embed_query_sync("work calls").embeddings[0]) == 8


def test_setup_stops_when_semantic_memory_cannot_be_prepared(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("filo.cli._prepare_semantic_memory", lambda: False)

    assert main(["--data-dir", str(tmp_path), "setup"]) == 2
    assert not (tmp_path / "filo.db").exists()
    assert not (tmp_path / "memory.key").exists()


def test_setup_does_not_pair_while_a_listener_polls_the_bot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: object
) -> None:
    selections = iter(["test", "en-US", True])
    monkeypatch.setattr("filo.cli._prepare_semantic_memory", lambda: True)
    monkeypatch.setattr(
        "filo.cli.questionary.select",
        lambda *args, **kwargs: SimpleNamespace(ask=lambda: next(selections)),
    )
    monkeypatch.setattr(
        "filo.cli.questionary.text",
        lambda *args, **kwargs: SimpleNamespace(ask=lambda: kwargs["default"]),
    )
    monkeypatch.setattr(
        "filo.cli.questionary.password",
        lambda *args, **kwargs: SimpleNamespace(ask=lambda: "secret-bot-token"),
    )
    monkeypatch.setattr("filo.cli._pair_telegram_user", lambda _token: pytest.fail("must not poll"))
    tmp_path.mkdir(exist_ok=True)

    with exclusive_lock(tmp_path / "telegram-poller.lock"):
        assert main(["--data-dir", str(tmp_path), "setup"]) == 2

    assert "listener is running" in capsys.readouterr().out  # type: ignore[attr-defined]
    assert MemoryStore(tmp_path).load_secret("telegram_bot_token") is None


def test_setup_saves_encrypted_defaults_used_by_telegram(
    tmp_path: Path, monkeypatch: object, capsys: object
) -> None:
    selections = iter(["test", "en-US", True, True, False])
    monkeypatch.setattr("filo.cli._prepare_semantic_memory", lambda: True)  # type: ignore[attr-defined]
    monkeypatch.setattr(  # type: ignore[attr-defined]
        "filo.cli.questionary.select",
        lambda *args, **kwargs: type("Prompt", (), {"ask": lambda _: next(selections)})(),
    )
    monkeypatch.setattr(  # type: ignore[attr-defined]
        "filo.cli.questionary.text",
        lambda *args, **kwargs: type("Prompt", (), {"ask": lambda _: kwargs["default"]})(),
    )
    monkeypatch.setattr(  # type: ignore[attr-defined]
        "filo.cli.questionary.password",
        lambda *args, **kwargs: type("Prompt", (), {"ask": lambda _: "secret-bot-token"})(),
    )
    monkeypatch.setattr("filo.cli.secrets.token_urlsafe", lambda _: "pair-code")  # type: ignore[attr-defined]

    class PairingBot:
        closed_count = 0

        def __init__(self, token: str) -> None:
            assert token == "secret-bot-token"

        def __enter__(self) -> "PairingBot":
            return self

        def __exit__(self, *_args: object) -> None:
            PairingBot.closed_count += 1

        def get_me(self) -> dict[str, str]:
            return {"username": "test_filo_bot"}

        def delete_webhook(self) -> None:
            pass

        def get_updates(self, offset: int | None, timeout: int = 30) -> list[dict]:
            if offset == -1:
                return []
            return [
                {
                    "update_id": 7,
                    "message": {
                        "from": {"id": 42, "first_name": "Test", "is_bot": False},
                        "chat": {"id": 42, "type": "private"},
                        "text": "/start pair-code",
                    },
                }
            ]

    monkeypatch.setattr("filo.cli.TelegramBot", PairingBot)  # type: ignore[attr-defined]
    monkeypatch.setattr(  # type: ignore[attr-defined]
        "filo.cli.TelegramChannel.run", lambda _: None
    )
    monkeypatch.setattr(  # type: ignore[attr-defined]
        "filo.cli._default_embedder", lambda **_: object()
    )
    monkeypatch.delenv("FILO_MODEL", raising=False)  # type: ignore[attr-defined]
    monkeypatch.delenv("FILO_LOCALE", raising=False)  # type: ignore[attr-defined]
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)  # type: ignore[attr-defined]
    monkeypatch.delenv("TELEGRAM_ALLOWED_USER_ID", raising=False)  # type: ignore[attr-defined]

    assert main(["--data-dir", str(tmp_path), "setup"]) == 0
    store = MemoryStore(tmp_path)
    state = store.load_app_state()
    assert state.default_model == "test"
    assert state.default_context_window_tokens == 128_000
    assert state.default_locale == "en-US"
    assert state.embedding_model == DEFAULT_EMBEDDING_MODEL
    assert state.telegram_allowed_user_id == 42
    assert store.load_secret("telegram_bot_token") == b"secret-bot-token"
    assert "secret-bot-token" not in json.dumps(store.export())
    assert b"secret-bot-token" not in store.database_path.read_bytes()

    assert main(["--data-dir", str(tmp_path), "telegram"]) == 0
    output = capsys.readouterr().out  # type: ignore[attr-defined]
    assert "Configuration saved securely" in output


def test_setup_can_install_telegram_background_service(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: object
) -> None:
    selections = iter(["test", "en-US", True, True, True])
    monkeypatch.setattr("filo.cli._prepare_semantic_memory", lambda: True)
    monkeypatch.setattr(
        "filo.cli.questionary.select",
        lambda *args, **kwargs: type("Prompt", (), {"ask": lambda _: next(selections)})(),
    )
    monkeypatch.setattr(
        "filo.cli.questionary.text",
        lambda *args, **kwargs: type("Prompt", (), {"ask": lambda _: kwargs["default"]})(),
    )
    monkeypatch.setattr(
        "filo.cli.questionary.password",
        lambda *args, **kwargs: type("Prompt", (), {"ask": lambda _: "secret-bot-token"})(),
    )
    monkeypatch.setattr("filo.cli.secrets.token_urlsafe", lambda _: "pair-code")

    class PairingBot:
        def __init__(self, _: str) -> None:
            pass

        def __enter__(self) -> "PairingBot":
            return self

        def __exit__(self, *_args: object) -> None:
            pass

        def get_me(self) -> dict[str, str]:
            return {"username": "test_bot"}

        def delete_webhook(self) -> None:
            pass

        def get_updates(self, offset: int | None, timeout: int = 30) -> list[dict]:
            if offset == -1:
                return []
            return [
                {
                    "update_id": 7,
                    "message": {
                        "from": {"id": 42, "first_name": "Test", "is_bot": False},
                        "chat": {"id": 42, "type": "private"},
                        "text": "/start pair-code",
                    },
                }
            ]

    installed: list[list[str]] = []
    executable = tmp_path / "filo"
    executable.write_text("#!/bin/sh\n")
    executable.chmod(0o755)
    monkeypatch.setattr("filo.cli.TelegramBot", PairingBot)
    monkeypatch.setattr("filo.cli.sys.argv", [str(executable)])
    monkeypatch.setattr(
        "filo.cli.telegram_service.install",
        lambda command, _, environment: installed.append(command) or "native service",
    )

    assert main(["--data-dir", str(tmp_path), "setup"]) == 0

    assert installed[0][-1] == "telegram"
    assert "background service installed and started" in capsys.readouterr().out


def test_setup_stores_remote_provider_key_encrypted(tmp_path: Path, monkeypatch: object) -> None:
    selections = iter(["openai:gpt-5.6-sol", "en-US", False])
    monkeypatch.setattr("filo.cli._prepare_semantic_memory", lambda: True)  # type: ignore[attr-defined]
    monkeypatch.setattr(  # type: ignore[attr-defined]
        "filo.cli.questionary.select",
        lambda *args, **kwargs: type("Prompt", (), {"ask": lambda _: next(selections)})(),
    )
    monkeypatch.setattr(  # type: ignore[attr-defined]
        "filo.cli.questionary.text",
        lambda *args, **kwargs: type("Prompt", (), {"ask": lambda _: kwargs["default"]})(),
    )
    monkeypatch.setattr(  # type: ignore[attr-defined]
        "filo.cli.questionary.password",
        lambda *args, **kwargs: type("Prompt", (), {"ask": lambda _: "private-api-key"})(),
    )

    assert main(["--data-dir", str(tmp_path), "setup"]) == 0

    store = MemoryStore(tmp_path)
    assert store.load_secret("openai_api_key") == b"private-api-key"
    assert store.load_app_state().embedding_model == DEFAULT_EMBEDDING_MODEL
    assert "private-api-key" not in json.dumps(store.export())
    assert b"private-api-key" not in store.database_path.read_bytes()


def test_setup_displays_and_overwrites_saved_context_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = MemoryStore(tmp_path)
    state = store.load_app_state()
    state.default_model = "test"
    state.default_context_window_tokens = 32_000
    state.default_locale = "en-US"
    store.save_app_state(state)
    selections = iter(["test", "en-US", False])
    context_prompt: dict[str, object] = {}
    monkeypatch.setattr("filo.cli._prepare_semantic_memory", lambda: True)
    monkeypatch.setattr(
        "filo.cli.questionary.select",
        lambda *args, **kwargs: type("Prompt", (), {"ask": lambda _: next(selections)})(),
    )

    def text_prompt(*args: object, **kwargs: object) -> object:
        context_prompt.update(kwargs)
        return type("Prompt", (), {"ask": lambda _: "64000"})()

    monkeypatch.setattr("filo.cli.questionary.text", text_prompt)

    assert main(["--data-dir", str(tmp_path), "setup"]) == 0

    saved = MemoryStore(tmp_path).load_app_state()
    assert context_prompt["default"] == "32000"
    assert "16000-128000" in str(context_prompt["instruction"])
    assert saved.default_context_window_tokens == 64_000


def test_setup_does_not_persist_provider_secret_when_later_cancelled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    selections = iter(["openai:gpt-5.6-sol", None])
    monkeypatch.setattr("filo.cli._prepare_semantic_memory", lambda: True)
    monkeypatch.setattr(
        "filo.cli.questionary.select",
        lambda *args, **kwargs: type("Prompt", (), {"ask": lambda _: next(selections)})(),
    )
    monkeypatch.setattr(
        "filo.cli.questionary.password",
        lambda *args, **kwargs: type("Prompt", (), {"ask": lambda _: "must-not-persist"})(),
    )

    assert main(["--data-dir", str(tmp_path), "setup"]) == 1
    store = MemoryStore(tmp_path)
    assert store.load_secret("openai_api_key") is None
    assert store.load_app_state().default_model is None


def test_setup_keeps_listener_state_written_while_it_waits_at_a_prompt(
    tmp_path: Path, monkeypatch: object
) -> None:
    store = MemoryStore(tmp_path)
    store.save_secret("telegram_bot_token", b"secret-bot-token")
    state = store.load_app_state()
    state.telegram_allowed_user_id = 42
    state.telegram_update_offset = 5
    store.save_app_state(state)
    selections = iter(["test", "en-US", True, False])

    def listener_writes_meanwhile(*args: object, **kwargs: object) -> object:
        running = MemoryStore(tmp_path)
        current = running.load_app_state()
        current.telegram_update_offset = 99
        current.telegram_consent_version = "listener-consent"
        running.save_app_state(current)
        return type("Prompt", (), {"ask": lambda _: kwargs["default"]})()

    monkeypatch.setattr("filo.cli._prepare_semantic_memory", lambda: True)  # type: ignore[attr-defined]
    monkeypatch.setattr(  # type: ignore[attr-defined]
        "filo.cli.questionary.select",
        lambda *args, **kwargs: type("Prompt", (), {"ask": lambda _: next(selections)})(),
    )
    monkeypatch.setattr("filo.cli.questionary.text", listener_writes_meanwhile)  # type: ignore[attr-defined]
    monkeypatch.setattr(  # type: ignore[attr-defined]
        "filo.cli.questionary.password",
        lambda *args, **kwargs: type("Prompt", (), {"ask": lambda _: ""})(),
    )
    monkeypatch.delenv("FILO_MODEL", raising=False)  # type: ignore[attr-defined]
    monkeypatch.delenv("FILO_LOCALE", raising=False)  # type: ignore[attr-defined]

    assert main(["--data-dir", str(tmp_path), "setup"]) == 0

    state = MemoryStore(tmp_path).load_app_state()
    assert state.default_model == "test"
    assert state.telegram_allowed_user_id == 42
    assert state.telegram_update_offset == 99
    assert state.telegram_consent_version == "listener-consent"


@pytest.mark.parametrize(
    ("model_spec", "secret_name", "env_name", "expected_cls"),
    [
        ("openai:gpt-6.2-sol", "openai_api_key", "OPENAI_API_KEY", OpenAIResponsesModel),
        (
            "anthropic:claude-sonnet-5-6",
            "anthropic_api_key",
            "ANTHROPIC_API_KEY",
            AnthropicModel,
        ),
        ("google:gemini-4-carbon", "google_api_key", "GOOGLE_API_KEY", GoogleModel),
        (
            "openrouter:anthropic/claude-sonnet-5-6",
            "openrouter_api_key",
            "OPENROUTER_API_KEY",
            OpenRouterModel,
        ),
        ("deepseek:deepseek-chat", "deepseek_api_key", "DEEPSEEK_API_KEY", OpenAIChatModel),
    ],
)
def test_provider_secrets_pass_directly_without_mutating_os_environ_and_cap_max_tokens(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    model_spec: str,
    secret_name: str,
    env_name: str,
    expected_cls: type[object],
) -> None:
    store = MemoryStore(tmp_path)
    store.save_secret(secret_name, b"stored-secret-key")
    monkeypatch.delenv(env_name, raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    model = _conversation_model(store, model_spec)

    assert isinstance(model, expected_cls)
    assert model.settings["max_tokens"] == MAX_REQUEST_OUTPUT_TOKENS  # type: ignore[index]
    assert env_name not in os.environ
    assert "GEMINI_API_KEY" not in os.environ


def test_codex_model_never_sets_max_tokens(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path)
    model = _conversation_model(store, DEFAULT_CODEX_MODEL, check_login=False)

    assert not isinstance(model, str)
    assert "max_tokens" not in (model.settings or {})


@pytest.mark.parametrize("bad_url", ["file:///etc/passwd", "ftp://example.com/v1", "http://"])
def test_ssrf_guard_rejects_non_http_local_and_ollama_urls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bad_url: str, capsys: object
) -> None:
    store = MemoryStore(tmp_path)
    monkeypatch.setenv("FILO_LOCAL_BASE_URL", bad_url)
    with pytest.raises(ValueError, match="http:// or https://"):
        _conversation_model(store, "local:qwen")
    assert _local_model_names() == []
    assert "invalid URL" in _local_endpoint_report()

    monkeypatch.delenv("FILO_LOCAL_BASE_URL", raising=False)
    monkeypatch.setenv("OLLAMA_BASE_URL", bad_url)
    with pytest.raises(ValueError, match="http:// or https://"):
        _conversation_model(store, "ollama:qwen")

    # End-to-end CLI returns clean exit code 2 without traceback.
    state = store.load_app_state()
    state.default_model = "ollama:qwen"
    state.embedding_model = DEFAULT_EMBEDDING_MODEL
    store.save_app_state(state)
    monkeypatch.setattr("filo.cli._default_embedder", lambda **_: object())
    assert main(["--data-dir", str(tmp_path), "chat", "--plain"]) == 2
    assert "Configuration error" in capsys.readouterr().out  # type: ignore[attr-defined]


def test_cleartext_local_api_key_warns_only_for_non_loopback_http(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    store = MemoryStore(tmp_path)
    monkeypatch.setenv("FILO_LOCAL_API_KEY", "secret-local-key")

    monkeypatch.setenv("FILO_LOCAL_BASE_URL", "http://rig.invalid:8080/v1")
    _conversation_model(store, "local:qwen")
    stderr = capsys.readouterr().err
    assert "FILO_LOCAL_API_KEY" in stderr
    assert "cleartext" in stderr
    assert "secret-local-key" not in stderr

    for safe_url in (
        "https://rig.invalid:8080/v1",
        "http://localhost:8080/v1",
        "http://127.0.0.1:8080/v1",
        "http://[::1]:8080/v1",
    ):
        monkeypatch.setenv("FILO_LOCAL_BASE_URL", safe_url)
        _conversation_model(store, "local:qwen")
        assert capsys.readouterr().err == ""


def test_telegram_service_uninstall_passes_data_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured: list[Path | None] = []
    monkeypatch.setattr(
        "filo.cli.telegram_service.uninstall",
        lambda *, data_dir=None: captured.append(data_dir) or True,
    )

    assert main(["--data-dir", str(tmp_path), "telegram-service", "uninstall"]) == 0
    assert captured == [tmp_path.resolve()]


def test_context_window_detection_covers_cloud_ollama_local_and_openrouter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Cloud models via genai-prices lookup_context_window (no HTTP).
    assert _model_context_window("deepseek:deepseek-chat") == 64_000
    assert _model_context_window("openai:gpt-6.2-sol") == MAX_CONTEXT_WINDOW_TOKENS
    assert _model_context_window("anthropic:claude-sonnet-5-6") == MAX_CONTEXT_WINDOW_TOKENS

    # 2. Ollama: derives origin from OLLAMA_BASE_URL; /api/ps wins over /api/show.
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://ollama-box:11434/v1")
    seen_urls: list[str] = []

    def ollama_ps_handler(request: httpx2.Request) -> httpx2.Response:
        seen_urls.append(str(request.url))
        if request.url.path == "/api/ps":
            return httpx2.Response(
                200,
                json={"models": [{"name": "qwen3:latest", "context_length": 40_960}]},
            )
        return httpx2.Response(404)

    monkeypatch.setattr("filo.cli._http_client", _mock_http_client(ollama_ps_handler))
    assert _model_context_window("ollama:qwen3") == 40_960
    assert seen_urls == ["http://ollama-box:11434/api/ps"]

    # Ollama: /api/show parameters num_ctx beats model_info.
    def ollama_num_ctx_handler(request: httpx2.Request) -> httpx2.Response:
        if request.url.path == "/api/ps":
            return httpx2.Response(200, json={"models": []})
        return httpx2.Response(
            200,
            json={
                "parameters": "temperature 0.7\nnum_ctx 32768\n",
                "model_info": {"qwen.context_length": 131_072},
            },
        )

    monkeypatch.setattr("filo.cli._http_client", _mock_http_client(ollama_num_ctx_handler))
    assert _model_context_window("ollama:qwen3") == 32_768

    # 3. local: llama.cpp /props -> default_generation_settings.n_ctx.
    monkeypatch.setenv("FILO_LOCAL_BASE_URL", "http://localhost:8080/v1")
    monkeypatch.delenv("FILO_LOCAL_API_KEY", raising=False)
    monkeypatch.setattr(
        "filo.cli._http_client",
        _mock_http_client(
            lambda req: (
                httpx2.Response(200, json={"default_generation_settings": {"n_ctx": 24_576}})
                if req.url.path == "/props"
                else httpx2.Response(404)
            )
        ),
    )
    assert _model_context_window("local:llama") == 24_576

    # local: LM Studio /api/v0/models prefers loaded_context_length over max_context_length.
    monkeypatch.setattr(
        "filo.cli._http_client",
        _mock_http_client(
            lambda req: (
                httpx2.Response(
                    200,
                    json={
                        "data": [
                            {
                                "id": "qwen-lms",
                                "loaded_context_length": 16_384,
                                "max_context_length": 65_536,
                            }
                        ]
                    },
                )
                if req.url.path == "/api/v0/models"
                else httpx2.Response(404)
            )
        ),
    )
    assert _model_context_window("local:qwen-lms") == 16_384

    # local: vLLM /v1/models max_model_len.
    monkeypatch.setattr(
        "filo.cli._http_client",
        _mock_http_client(
            lambda req: (
                httpx2.Response(
                    200,
                    json={"data": [{"id": "vllm-model", "max_model_len": 49_152}]},
                )
                if req.url.path == "/v1/models"
                else httpx2.Response(404)
            )
        ),
    )
    assert _model_context_window("local:vllm-model") == 49_152

    # local: all probes fail soft to MAX_CONTEXT_WINDOW_TOKENS.
    monkeypatch.setattr(
        "filo.cli._http_client",
        _mock_http_client(lambda req: httpx2.Response(404)),
    )
    assert _model_context_window("local:unknown") == MAX_CONTEXT_WINDOW_TOKENS

    # 4. openrouter: /api/v1/models fallback and soft failure.
    monkeypatch.setattr(
        "filo.cli._http_client",
        _mock_http_client(
            lambda req: httpx2.Response(
                200,
                json={"data": [{"id": "custom/small-ctx", "context_length": 32_768}]},
            )
        ),
    )
    assert _model_context_window("openrouter:custom/small-ctx") == 32_768
    monkeypatch.setattr(
        "filo.cli._http_client",
        _mock_http_client(lambda req: httpx2.Response(503)),
    )
    assert _model_context_window("openrouter:custom/missing") == MAX_CONTEXT_WINDOW_TOKENS


def test_export_output_uses_atomic_owner_only_write(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    store = MemoryStore(tmp_path / "data")
    session = store.start_session()
    store.save_turn(session, "Hello", "Hi there", [])
    out_file = tmp_path / "export.json"

    assert main(["--data-dir", str(tmp_path / "data"), "export", "--output", str(out_file)]) == 0
    assert out_file.exists()
    assert not list(tmp_path.glob("*.tmp"))
    payload = json.loads(out_file.read_text(encoding="utf-8"))
    assert payload["messages"][0]["content"] == "Hello"
    if sys.platform != "win32":
        assert out_file.stat().st_mode & 0o777 == 0o600
    assert f"Exported to {out_file}" in capsys.readouterr().out


def test_doctor_reports_provider_key_permissions_and_linux_linger_without_leaking_keys(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    store = _paired_telegram(tmp_path)
    state = store.load_app_state()
    state.default_model = "anthropic:claude-sonnet-5-6"
    store.save_app_state(state)
    store.save_secret("anthropic_api_key", b"sk-ant-super-secret-value")
    monkeypatch.setattr(
        "filo.cli.telegram_service.status",
        lambda: SimpleNamespace(installed=True, running=True, detail=""),
    )
    monkeypatch.setattr("filo.cli.telegram_service.linux_linger_status", lambda: False)
    # Must make zero HTTP calls.
    monkeypatch.setattr(
        "filo.cli._http_client",
        lambda **_: pytest.fail("doctor must not make network calls for cloud models"),
    )

    assert main(["--data-dir", str(tmp_path), "doctor"]) == 0

    output = capsys.readouterr().out
    assert "Provider API key: configured (Anthropic API key, encrypted store)" in output
    assert "sk-ant-super-secret-value" not in output
    assert "File permissions:" in output
    assert "memory.key" in output
    assert "filo.db" in output
    assert "Linux systemd linger: disabled" in output
    assert "loginctl enable-linger" in output


def test_permission_hygiene_report_flags_broad_modes_and_unverifiable_acls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    key_file = tmp_path / "memory.key"
    db_file = tmp_path / "filo.db"
    key_file.write_bytes(b"k")
    db_file.write_bytes(b"d")

    if sys.platform != "win32":
        key_file.chmod(0o644)
        db_file.chmod(0o600)
        report = _permission_hygiene_report(tmp_path, platform="linux")
        assert "memory.key too broad (0644; expected 0600)" in report
        assert "filo.db ok (0600)" in report
    else:
        # Fresh file in temp dir carries inherited ACLs until restricted.
        restrict_owner_only(db_file)
        win_report = _permission_hygiene_report(tmp_path, platform="win32")
        assert "memory.key too broad" in win_report
        assert "filo.db ok (Windows NTFS owner-only)" in win_report

    # When permission inspection returns None (e.g. FAT32/unsupported FS), report unable to verify.
    monkeypatch.setattr("filo.cli.is_owner_only", lambda _path: None)
    unverified_win = _permission_hygiene_report(tmp_path, platform="win32")
    assert "memory.key unable to verify" in unverified_win
    assert "filo.db unable to verify" in unverified_win
    unverified_posix = _permission_hygiene_report(tmp_path, platform="linux")
    assert "memory.key unable to verify" in unverified_posix
    assert "filo.db unable to verify" in unverified_posix


def test_report_failure_passes_model_and_locale_for_provider_aware_notices(
    tmp_path: Path,
) -> None:
    store = MemoryStore(tmp_path)
    state = store.load_app_state()
    state.default_model = "anthropic:claude-sonnet-5-6"
    store.save_app_state(state)
    session = SimpleNamespace(
        model="anthropic:claude-sonnet-5-6",
        locale="it-IT",
        memory_mode=MemoryMode.STANDARD,
    )
    error = ModelHTTPError(
        status_code=401,
        model_name="claude-sonnet-5-6",
        body={"error": {"type": "authentication_error", "message": "invalid x-api-key"}},
    )

    notice = _report_failure(error, session, store)  # type: ignore[arg-type]

    assert "Anthropic" in notice
    assert "/crisis mostra i contatti di emergenza" in notice
    assert store.last_failure()["kind"] == "login"  # type: ignore[index]


def test_slash_views_format_case_memory_sessions_and_interventions_cleanly(
    tmp_path: Path,
) -> None:
    store = MemoryStore(tmp_path)
    session = store.start_session()
    msg_id = store.save_turn(session, "I postpone calls when tired.", "Let us look at that.", [])
    claim = store.add_user_reports(
        [
            UserReport(
                kind=MemoryKind.PATTERN,
                content="I postpone calls when tired.",
                evidence_quote="I postpone calls when tired.",
            )
        ],
        msg_id,
        "I postpone calls when tired.",
    )[0]
    store.save_formulation_links({"presenting_concerns": [claim.id]})
    store.create_intervention(
        skill="take-a-small-step",
        description="Make one two-minute call",
        state=InterventionState.AGREED,
        linked_claim_ids=[claim.id],
        evidence_message_id=msg_id,
        consent_quote="I postpone calls when tired.",
        evidence_text="I postpone calls when tired.",
    )
    fake_session = SimpleNamespace(memory=store, locale="en-US")

    for cmd, heading in (
        ("/case", "SHARED FORMULATION"),
        ("/memory", "ACTIVE MEMORY"),
        ("/sessions", "SESSIONS"),
        (f"/sessions {session.id}", f"SESSION {session.id}"),
        ("/interventions", "INTERVENTIONS"),
    ):
        lines: list[str] = []
        assert _chat_command(cmd, fake_session, store, output=lines.append) is True  # type: ignore[arg-type]
        rendered = "\n".join(lines)
        assert heading in rendered
        assert not rendered.lstrip().startswith(("{", "["))


def test_tui_wires_defer_consolidation_true_and_plain_keeps_false(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = MemoryStore(tmp_path)
    state = store.load_app_state()
    state.default_model = "test"
    state.embedding_model = DEFAULT_EMBEDDING_MODEL
    store.save_app_state(state)
    seen: list[bool] = []

    def capture_session(*_args: object, defer_consolidation: bool = False, **_kwargs: object):
        seen.append(defer_consolidation)
        return object()

    monkeypatch.setattr("filo.cli._default_embedder", lambda **_: object())
    monkeypatch.setattr("filo.cli._verify_embedding_inference", lambda *_: 1024)
    monkeypatch.setattr("filo.cli.ChatSession", capture_session)
    monkeypatch.setattr("filo.cli._chat", lambda *_: 0)
    monkeypatch.setattr("filo.cli._chat_tui", lambda *_: 0)

    monkeypatch.setattr("filo.cli._uses_tui", lambda _: True)
    assert main(["--data-dir", str(tmp_path), "chat"]) == 0
    monkeypatch.setattr("filo.cli._uses_tui", lambda _: False)
    assert main(["--data-dir", str(tmp_path), "chat", "--plain"]) == 0

    assert seen == [True, False]


def test_session_model_name_preserves_provider_for_ollama_openrouter_and_local_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = MemoryStore(tmp_path)
    state = store.load_app_state()
    state.default_model = "openai:gpt-6.2-sol"
    state.embedding_model = DEFAULT_EMBEDDING_MODEL
    store.save_app_state(state)

    # 1. ollama:qwen3:8b preserves ollama: system even without configured_model.
    ollama_model = _conversation_model(store, "ollama:qwen3:8b")
    ollama_session = SimpleNamespace(
        model=ollama_model, locale="en-US", memory_mode=MemoryMode.STANDARD
    )
    assert session_model_name(ollama_session, state.default_model) == "ollama:qwen3:8b"
    ollama_notice = _report_failure(
        ModelHTTPError(status_code=401, model_name="qwen3:8b", body=None),
        ollama_session,  # type: ignore[arg-type]
        store,
    )
    assert "Ollama" in ollama_notice
    assert "Qwen3" not in ollama_notice

    # 2. openrouter:deepseek/deepseek-chat:free preserves openrouter: system (never blames ChatGPT).
    store.save_secret("openrouter_api_key", b"sk-or-test")
    or_model = _conversation_model(store, "openrouter:deepseek/deepseek-chat:free")
    or_session = SimpleNamespace(model=or_model, locale="en-US", memory_mode=MemoryMode.STANDARD)
    assert (
        session_model_name(or_session, state.default_model)
        == "openrouter:deepseek/deepseek-chat:free"
    )
    or_notice = _report_failure(
        ModelHTTPError(status_code=401, model_name="deepseek/deepseek-chat:free", body=None),
        or_session,  # type: ignore[arg-type]
        store,
    )
    assert "OpenRouter" in or_notice
    assert "ChatGPT" not in or_notice

    # 3. --model local:foo overrides saved openai: default via configured_model on ChatSession.
    captured_configured: list[str | None] = []
    monkeypatch.setattr("filo.cli._default_embedder", lambda **_: object())
    monkeypatch.setattr("filo.cli._uses_tui", lambda _: False)

    def capture_session(
        model: object, *_args: object, configured_model: str | None = None, **_kwargs: object
    ):
        captured_configured.append(configured_model)
        return SimpleNamespace(
            model=model,
            configured_model=configured_model,
            locale="en-US",
            memory_mode=MemoryMode.STANDARD,
        )

    monkeypatch.setattr("filo.cli.ChatSession", capture_session)
    monkeypatch.setattr("filo.cli._chat", lambda *_: 0)
    monkeypatch.setenv("FILO_LOCAL_BASE_URL", "http://localhost:8080/v1")
    monkeypatch.delenv("FILO_LOCAL_API_KEY", raising=False)
    assert main(["--data-dir", str(tmp_path), "chat", "--plain", "--model", "local:foo"]) == 0
    assert captured_configured == ["local:foo"]

    local_session = SimpleNamespace(
        model=_conversation_model(store, "local:foo"),
        configured_model="local:foo",
        locale="en-US",
        memory_mode=MemoryMode.STANDARD,
    )
    assert session_model_name(local_session, state.default_model) == "local:foo"
    local_notice = _report_failure(
        ModelHTTPError(status_code=401, model_name="foo", body=None),
        local_session,  # type: ignore[arg-type]
        store,
    )
    assert "local server API key" in local_notice
    assert "OpenAI" not in local_notice

    # 4. Known provider alias already present in model_name is not double-prefixed.
    prefixed_session = SimpleNamespace(
        model=SimpleNamespace(system="anthropic", model_name="anthropic:claude-sonnet-5-6"),
        locale="en-US",
        memory_mode=MemoryMode.STANDARD,
    )
    assert (
        session_model_name(prefixed_session, state.default_model) == "anthropic:claude-sonnet-5-6"
    )


def test_ephemeral_mode_isolates_correct_forget_and_tui_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    disk_store = MemoryStore(tmp_path)
    state = disk_store.load_app_state()
    state.default_model = "test"
    state.embedding_model = DEFAULT_EMBEDDING_MODEL
    disk_store.save_app_state(state)
    disk_session = disk_store.start_session()
    disk_msg = disk_store.save_turn(disk_session, "Disk concern.", "Noted.", [])
    disk_claim = disk_store.add_user_reports(
        [
            UserReport(
                kind=MemoryKind.PATTERN,
                content="Disk concern.",
                evidence_quote="Disk concern.",
            )
        ],
        disk_msg,
        "Disk concern.",
    )[0]

    ephemeral_store = MemoryStore(ephemeral=True)
    eph_session_rec = ephemeral_store.start_session()
    eph_msg = ephemeral_store.save_turn(eph_session_rec, "Ephemeral concern.", "Noted.", [])
    eph_claim = ephemeral_store.add_user_reports(
        [
            UserReport(
                kind=MemoryKind.PATTERN,
                content="Ephemeral concern.",
                evidence_quote="Ephemeral concern.",
            )
        ],
        eph_msg,
        "Ephemeral concern.",
    )[0]
    ephemeral_session = SimpleNamespace(
        memory=ephemeral_store,
        locale="en-US",
        memory_mode=MemoryMode.EPHEMERAL,
    )

    # /correct and /forget on a disk claim ID must NOT mutate disk_store.
    out_correct: list[str] = []
    assert (
        _chat_command(
            f"/correct {disk_claim.id} Overwritten",
            ephemeral_session,  # type: ignore[arg-type]
            disk_store,
            output=out_correct.append,
        )
        is True
    )
    assert disk_store.list_claims()[0].content == "Disk concern."

    out_forget: list[str] = []
    assert (
        _chat_command(
            f"/forget {disk_claim.id}",
            ephemeral_session,  # type: ignore[arg-type]
            disk_store,
            output=out_forget.append,
        )
        is True
    )
    assert len(disk_store.list_claims()) == 1
    assert disk_store.list_claims()[0].id == disk_claim.id

    # /correct and /forget on an ephemeral claim ID mutate ephemeral_store only.
    assert (
        _chat_command(
            f"/correct {eph_claim.id} Updated ephemeral concern.",
            ephemeral_session,  # type: ignore[arg-type]
            disk_store,
            output=lambda _: None,
        )
        is True
    )
    assert ephemeral_store.list_claims()[0].content == "Updated ephemeral concern."
    assert (
        _chat_command(
            f"/forget {eph_claim.id}",
            ephemeral_session,  # type: ignore[arg-type]
            disk_store,
            output=lambda _: None,
        )
        is True
    )
    assert ephemeral_store.list_claims() == []
    assert disk_store.list_claims()[0].content == "Disk concern."

    # `filo chat --memory-mode ephemeral` passes the ephemeral conversation_store to _chat_tui.
    tui_calls: list[tuple[Any, MemoryStore, MemoryStore | None]] = []
    monkeypatch.setattr("filo.cli._uses_tui", lambda _: True)
    monkeypatch.setattr("filo.cli._default_embedder", lambda **_: object())
    monkeypatch.setattr("filo.cli._verify_embedding_inference", lambda *_: 1024)
    monkeypatch.setattr(
        "filo.cli._chat_tui",
        lambda session, store, conv_store=None: tui_calls.append((session, store, conv_store)) or 0,
    )
    assert main(["--data-dir", str(tmp_path), "chat", "--memory-mode", "ephemeral"]) == 0
    assert len(tui_calls) == 1
    tui_session, passed_disk_store, passed_conv_store = tui_calls[0]
    assert passed_conv_store is not None
    assert passed_conv_store is tui_session.memory
    assert passed_conv_store is not passed_disk_store
    assert passed_conv_store.active_session() is None


@pytest.mark.parametrize(
    ("model_spec", "env_vars", "secret_name", "expected_label"),
    [
        ("openai:gpt-6.2-sol", ("OPENAI_API_KEY",), "openai_api_key", "OpenAI API key"),
        (
            "anthropic:claude-sonnet-5-6",
            ("ANTHROPIC_API_KEY",),
            "anthropic_api_key",
            "Anthropic API key",
        ),
        (
            "google:gemini-4-carbon",
            ("GOOGLE_API_KEY", "GEMINI_API_KEY"),
            "google_api_key",
            "Google API key",
        ),
        (
            "openrouter:anthropic/claude-sonnet-5-6",
            ("OPENROUTER_API_KEY",),
            "openrouter_api_key",
            "OpenRouter API key",
        ),
        ("deepseek:deepseek-chat", ("DEEPSEEK_API_KEY",), "deepseek_api_key", "DeepSeek API key"),
    ],
)
def test_missing_tier2_api_key_handled_cleanly_in_cli_and_deferred_in_telegram(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    model_spec: str,
    env_vars: tuple[str, ...],
    secret_name: str,
    expected_label: str,
) -> None:
    store = _paired_telegram(tmp_path)
    state = store.load_app_state()
    state.default_model = model_spec
    state.embedding_model = DEFAULT_EMBEDDING_MODEL
    store.save_app_state(state)
    for var in env_vars:
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr("filo.cli._default_embedder", lambda **_: object())

    # CLI exits cleanly with code 2 and "Configuration error" (no traceback).
    assert main(["--data-dir", str(tmp_path), "chat", "--plain"]) == 2
    output = capsys.readouterr().out
    assert "Configuration error:" in output

    # Telegram listener starts cleanly without crash-looping and reports SetupProblem per turn.
    channels: list[Any] = []
    monkeypatch.setattr("filo.cli.TelegramChannel.run", lambda channel: channels.append(channel))
    assert main(["--data-dir", str(tmp_path), "telegram"]) == 0
    (channel,) = channels
    pack = ProtocolPack.load(Path("protocols/transdiagnostic"))
    probe_session = ChatSession(
        channel.session.model,
        pack,
        MemoryStore(ephemeral=True),
        "en-US",
        configured_model=model_spec,
    )
    with pytest.raises(SetupProblem, match=expected_label) as exc_info:
        probe_session.respond("Hello")
    classified = classify(exc_info.value, model=model_spec, locale="en-US")
    assert classified.kind is FailureKind.SETUP
    assert expected_label in classified.message

    # Saving the key later allows the running listener's deferred model to resolve without restart.
    store.save_secret(secret_name, b"newly-saved-key")
    resolved = channel.session.model._resolve()
    assert not isinstance(resolved, str)
    assert resolved.settings["max_tokens"] == MAX_REQUEST_OUTPUT_TOKENS


def test_url_credentials_are_rejected_and_redacted_and_loopback_excludes_subdomains(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    store = MemoryStore(tmp_path)
    state = store.load_app_state()
    state.default_model = "local:qwen"
    state.embedding_model = DEFAULT_EMBEDDING_MODEL
    store.save_app_state(state)
    monkeypatch.setattr("filo.cli._default_embedder", lambda **_: object())

    for bad_url in (
        "http://alice:super-secret@127.0.0.1:8080/v1",
        "https://bob@example.invalid:8443/v1",
        "ftp://alice:super-secret@example.invalid/v1",
    ):
        monkeypatch.setenv("FILO_LOCAL_BASE_URL", bad_url)
        with pytest.raises(ValueError) as exc_info:
            _conversation_model(store, "local:qwen")
        assert "alice" not in str(exc_info.value)
        assert "bob" not in str(exc_info.value)
        assert "super-secret" not in str(exc_info.value)

        report = _local_endpoint_report()
        assert "invalid URL" in report
        assert "alice" not in report
        assert "bob" not in report
        assert "super-secret" not in report

        assert main(["--data-dir", str(tmp_path), "chat", "--plain"]) == 2
        cli_out = capsys.readouterr().out
        assert "Configuration error:" in cli_out
        assert "super-secret" not in cli_out
        assert "alice" not in cli_out

    # *.localhost is NOT treated as loopback and must trigger the cleartext-key warning.
    monkeypatch.setenv("FILO_LOCAL_API_KEY", "local-key-secret")
    monkeypatch.setenv("FILO_LOCAL_BASE_URL", "http://sub.localhost:8080/v1")
    _conversation_model(store, "local:qwen")
    stderr = capsys.readouterr().err
    assert "cleartext" in stderr
    assert "sub.localhost" in stderr
    assert "local-key-secret" not in stderr

    # Exact localhost remains loopback (no warning).
    monkeypatch.setenv("FILO_LOCAL_BASE_URL", "http://localhost:8080/v1")
    _conversation_model(store, "local:qwen")
    assert capsys.readouterr().err == ""


def test_export_writes_directly_for_non_regular_target_without_atomic_temp_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    store = MemoryStore(tmp_path / "data")
    session = store.start_session()
    store.save_turn(session, "Export me", "Sure", [])
    target = tmp_path / "pseudo-stdout"
    target.write_text("", encoding="utf-8")

    real_stat = Path.stat

    def fake_stat(self: Path, *args: Any, **kwargs: Any) -> Any:
        result = real_stat(self, *args, **kwargs)
        if self == target:
            return SimpleNamespace(st_mode=stat.S_IFCHR | 0o620)
        return result

    monkeypatch.setattr(Path, "stat", fake_stat)
    monkeypatch.setattr(
        "filo.cli.atomic_write_text",
        lambda *_args, **_kwargs: pytest.fail(
            "atomic_write_text must not run for non-regular file"
        ),
    )

    assert main(["--data-dir", str(tmp_path / "data"), "export", "--output", str(target)]) == 0
    payload = json.loads(target.read_text(encoding="utf-8"))
    assert payload["messages"][0]["content"] == "Export me"
    assert f"Exported to {target}" in capsys.readouterr().out


def test_pair_telegram_user_always_closes_bot_client(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    closed: list[bool] = []

    class ClosingBot:
        def __init__(self, _token: str) -> None:
            pass

        def __enter__(self) -> "ClosingBot":
            return self

        def __exit__(self, *_args: object) -> None:
            closed.append(True)

        def get_me(self) -> dict[str, str]:
            raise KeyboardInterrupt

    monkeypatch.setattr("filo.cli.TelegramBot", ClosingBot)
    with pytest.raises(KeyboardInterrupt):
        _pair_telegram_user("token")
    assert closed == [True]


def test_doctor_reports_ollama_endpoint_without_leaking_userinfo_or_creating_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # Fresh non-existent dir: zero store creation even with OLLAMA_BASE_URL set.
    missing_dir = tmp_path / "fresh"
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://localhost:11434/v1")
    assert main(["--data-dir", str(missing_dir), "doctor"]) == 0
    assert not missing_dir.exists()
    capsys.readouterr()

    # Configured ollama: model probes /api/tags via _endpoint_root.
    store = MemoryStore(tmp_path / "data")
    state = store.load_app_state()
    state.default_model = "ollama:qwen3:8b"
    store.save_app_state(state)
    seen_urls: list[str] = []

    def ok_handler(request: httpx2.Request) -> httpx2.Response:
        seen_urls.append(str(request.url))
        return httpx2.Response(200, json={"models": []})

    monkeypatch.setenv("OLLAMA_BASE_URL", "https://proxy.example.invalid/ollama/v1")
    monkeypatch.setattr("filo.cli._http_client", _mock_http_client(ok_handler))
    assert main(["--data-dir", str(tmp_path / "data"), "doctor"]) == 0
    out = capsys.readouterr().out
    assert "Ollama server: https://proxy.example.invalid/ollama/v1 reachable" in out
    assert seen_urls == ["https://proxy.example.invalid/ollama/api/tags"]

    # Embedded credentials in OLLAMA_BASE_URL are rejected and never printed.
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://user:topsecret@127.0.0.1:11434/v1")
    report = _ollama_endpoint_report()
    assert "invalid URL" in report
    assert "user" not in report
    assert "topsecret" not in report


def test_ollama_setup_strips_leading_prefix_and_context_window_preserves_subpath(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("filo.cli._local_model_names", list)
    monkeypatch.setattr(
        "filo.cli.questionary.select",
        lambda *_, **__: SimpleNamespace(ask=lambda: "ollama:"),
    )
    validators: list[Any] = []

    def fake_text(*_args: object, **kwargs: object) -> object:
        validators.append(kwargs["validate"])
        return SimpleNamespace(ask=lambda: "  ollama:qwen3:8b  ")

    monkeypatch.setattr("filo.cli.questionary.text", fake_text)
    assert _select_model() == "ollama:qwen3:8b"
    assert validators[0]("ollama:qwen3:8b") is True
    assert validators[0]("ollama:   ") is False

    # Reverse-proxied subpath is preserved by _endpoint_root in _ollama_context_window.
    seen_urls: list[str] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        seen_urls.append(str(request.url))
        if request.url.path == "/ollama/api/ps":
            return httpx2.Response(200, json={"models": []})
        assert request.url.path == "/ollama/api/show"
        return httpx2.Response(200, json={"model_info": {"qwen.context_length": 49_152}})

    monkeypatch.setenv("OLLAMA_BASE_URL", "https://proxy.example.invalid/ollama/v1")
    monkeypatch.setattr("filo.cli._http_client", _mock_http_client(handler))
    assert _model_context_window("ollama:qwen3:8b") == 49_152
    assert seen_urls == [
        "https://proxy.example.invalid/ollama/api/ps",
        "https://proxy.example.invalid/ollama/api/show",
    ]


def test_plain_chat_banner_matches_paginated_help_commands(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    store = MemoryStore(tmp_path)
    state = store.load_app_state()
    state.consent_version = "alpha-4"
    store.save_app_state(state)
    monkeypatch.setattr("builtins.input", lambda _: "/quit")
    session = SimpleNamespace(locale="en-US", memory_mode=MemoryMode.STANDARD)

    assert _chat(session, store) == 0  # type: ignore[arg-type]
    output = capsys.readouterr().out
    assert "/memory [page], /sessions [page|id], /interventions [page]" in output


def test_telegram_background_log_loads_safe_env_and_redirects_owner_only_log(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _paired_telegram(tmp_path)
    env_file = tmp_path / "filo-telegram-env.json"
    env_file.write_text(
        json.dumps(
            {
                "FILO_LOCAL_BASE_URL": "http://localhost:8080/v1",
                "OLLAMA_BASE_URL": "http://127.0.0.1:11434/v1",
                "PYTHONUNBUFFERED": "1",
                "OPENAI_API_KEY": "must-be-ignored",
                "TELEGRAM_BOT_TOKEN": "must-be-ignored",
                "BAD-NAME": "must-be-ignored",
                "EMPTY_VAL": "",
                "CRED_URL": "http://user:pass@example.invalid/v1",
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("FILO_LOCAL_BASE_URL", "http://already-set:9999/v1")
    monkeypatch.delenv("OLLAMA_BASE_URL", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    monkeypatch.delenv("CRED_URL", raising=False)

    observed_env: dict[str, str | None] = {}

    def fake_run(_channel: Any) -> None:
        observed_env["FILO_LOCAL_BASE_URL"] = os.getenv("FILO_LOCAL_BASE_URL")
        observed_env["OLLAMA_BASE_URL"] = os.getenv("OLLAMA_BASE_URL")
        observed_env["OPENAI_API_KEY"] = os.getenv("OPENAI_API_KEY")
        observed_env["TELEGRAM_BOT_TOKEN"] = os.getenv("TELEGRAM_BOT_TOKEN")
        observed_env["CRED_URL"] = os.getenv("CRED_URL")
        print("stdout line from listener")
        print("stderr line from listener", file=sys.stderr)

    monkeypatch.setattr("filo.cli.TelegramChannel.run", fake_run)
    orig_stdout = sys.stdout
    orig_stderr = sys.stderr

    # Verify flag parses cleanly and is hidden from help text.
    parsed = build_parser().parse_args(["telegram", "--background-log"])
    assert parsed.background_log is True

    assert main(["--data-dir", str(tmp_path), "telegram", "--background-log"]) == 0
    assert sys.stdout is orig_stdout
    assert sys.stderr is orig_stderr

    # setdefault preserved existing env var, applied safe ones, and ignored secrets/invalid entries.
    assert observed_env == {
        "FILO_LOCAL_BASE_URL": "http://already-set:9999/v1",
        "OLLAMA_BASE_URL": "http://127.0.0.1:11434/v1",
        "OPENAI_API_KEY": None,
        "TELEGRAM_BOT_TOKEN": None,
        "CRED_URL": None,
    }

    log_path = tmp_path / "filo-telegram.log"
    assert log_path.is_file()
    log_text = log_path.read_text(encoding="utf-8")
    assert "stdout line from listener" in log_text
    assert "stderr line from listener" in log_text
    assert is_owner_only(log_path) is True
