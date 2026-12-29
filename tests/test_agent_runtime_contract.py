import asyncio
import json
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from pydantic_ai import CancellationToken, models
from pydantic_ai.exceptions import AgentRunError, RunCancelled, UsageLimitExceeded
from pydantic_ai.models import Model, ModelRequestParameters, StreamedResponse
from pydantic_ai.models.function import DeltaToolCall, FunctionModel
from pydantic_ai.usage import RequestUsage

from filo.chat import ChatSession, ChatTurn, TurnResult, TurnStreamEvent, TurnStreamKind
from filo.memory import MemoryStore
from filo.protocol import ProtocolPack

models.ALLOW_MODEL_REQUESTS = False


def _pack() -> ProtocolPack:
    return ProtocolPack.load(Path("protocols/transdiagnostic"))


def _record_user_report_call() -> dict[int, DeltaToolCall]:
    return {
        0: DeltaToolCall(
            name="record_user_reports",
            json_args=json.dumps(
                {
                    "reports": [
                        {
                            "kind": "pattern",
                            "content": "pressure at work",
                            "evidence_quote": "pressure at work",
                        }
                    ]
                }
            ),
            tool_call_id="record",
        )
    }


def _has_tool_return(messages: list[Any]) -> bool:
    return any(
        getattr(part, "part_kind", "") == "tool-return"
        for message in messages
        for part in message.parts
    )


def test_staged_action_is_not_committed_when_final_reply_never_validates(tmp_path) -> None:
    async def stream(messages: list[Any], _info: Any):
        yield "x" * 4_001 if _has_tool_return(messages) else _record_user_report_call()

    store = MemoryStore(tmp_path)
    with pytest.raises(AgentRunError):
        ChatSession(FunctionModel(stream_function=stream), _pack(), store, "en-US").respond(
            "I feel pressure at work."
        )
    assert store.list_claims() == []
    assert store.session_transcript(store.active_session().id) == ""  # type: ignore[union-attr]


def test_staged_action_commits_once_after_output_retry(tmp_path) -> None:
    attempts = 0

    async def stream(messages: list[Any], _info: Any):
        nonlocal attempts
        if not _has_tool_return(messages):
            yield _record_user_report_call()
            return
        attempts += 1
        yield "x" * 4_001 if attempts == 1 else "What creates the most pressure?"

    store = MemoryStore(tmp_path)
    turn = ChatSession(FunctionModel(stream_function=stream), _pack(), store, "en-US").respond(
        "I feel pressure at work."
    )
    assert turn.text == "What creates the most pressure?"
    assert [item.content for item in store.list_claims()] == ["pressure at work"]


def test_stream_replaces_rejected_draft_and_persists_only_valid_reply(tmp_path) -> None:
    attempts = 0

    async def stream(_messages: list[Any], _info: Any):
        nonlocal attempts
        attempts += 1
        yield "x" * 4_001 if attempts == 1 else "**Valid reply.**"

    events: list[TurnStreamEvent] = []
    store = MemoryStore(tmp_path)
    turn = ChatSession(FunctionModel(stream_function=stream), _pack(), store, "en-US").respond(
        "Please answer.",
        on_event=events.append,
    )
    replies = [event.text for event in events if event.kind is TurnStreamKind.REPLY]
    assert "" in replies  # ModelResponseRejectedEvent cleared the rejected draft before retry
    assert replies[-1] == turn.text == "**Valid reply.**"
    transcript = store.session_transcript(store.active_session().id)  # type: ignore[union-attr]
    assert "x" * 4_001 not in transcript


def test_tool_input_and_output_are_emitted_before_reply(tmp_path) -> None:
    async def stream(messages: list[Any], _info: Any):
        yield "A reply" if _has_tool_return(messages) else _record_user_report_call()

    events: list[TurnStreamEvent] = []
    ChatSession(
        FunctionModel(stream_function=stream), _pack(), MemoryStore(tmp_path), "en-US"
    ).respond("I feel pressure at work.", on_event=events.append)
    assert [event.kind for event in events][:2] == [
        TurnStreamKind.TOOL_INPUT,
        TurnStreamKind.TOOL_OUTPUT,
    ]
    assert events[-1].kind is TurnStreamKind.REPLY


def test_repeated_identical_write_is_idempotent(tmp_path) -> None:
    async def stream(messages: list[Any], _info: Any):
        returns = sum(
            getattr(part, "part_kind", "") == "tool-return"
            for message in messages
            for part in message.parts
        )
        if returns == 0:
            yield _record_user_report_call()
        elif returns == 1:
            duplicate = _record_user_report_call()
            duplicate[0].tool_call_id = "duplicate"
            yield duplicate
        else:
            yield "Thanks for clarifying."

    store = MemoryStore(tmp_path)
    ChatSession(FunctionModel(stream_function=stream), _pack(), store, "en-US").respond(
        "I feel pressure at work."
    )
    assert len(store.list_claims()) == 1
    metadata = next(
        message["turn_metadata"]
        for message in store.export()["messages"]
        if "turn_metadata" in message
    )
    assert metadata["tool_call_counts"] == {"record_user_reports": 2}


def test_distinct_write_calls_share_cumulative_turn_invariants(tmp_path) -> None:
    async def stream(messages: list[Any], _info: Any):
        returns = sum(
            getattr(part, "part_kind", "") == "tool-return"
            for message in messages
            for part in message.parts
        )
        if returns == 0:
            yield _record_user_report_call()
        elif returns == 1:
            yield {
                0: DeltaToolCall(
                    name="record_user_reports",
                    json_args=json.dumps(
                        {
                            "reports": [
                                {
                                    "kind": "preference",
                                    "content": "I want concise questions",
                                    "evidence_quote": "I want concise questions",
                                }
                            ]
                        }
                    ),
                    tool_call_id="preference",
                )
            }
        else:
            yield "I will keep both points in mind."

    store = MemoryStore(tmp_path)
    ChatSession(FunctionModel(stream_function=stream), _pack(), store, "en-US").respond(
        "I feel pressure at work, and I want concise questions."
    )
    assert {item.content for item in store.list_claims()} == {
        "pressure at work",
        "I want concise questions",
    }


def test_next_turn_receives_successful_tool_graph_without_case_envelope_persistence(
    tmp_path,
) -> None:
    async def first(messages: list[Any], _info: Any):
        yield "What happens then?" if _has_tool_return(messages) else _record_user_report_call()

    store = MemoryStore(tmp_path)
    ChatSession(FunctionModel(stream_function=first), _pack(), store, "en-US").respond(
        "I feel pressure at work."
    )
    received: list[str] = []

    async def second(messages: list[Any], _info: Any):
        received.extend(part.part_kind for message in messages for part in message.parts)
        yield "We can take this slowly."

    ChatSession(FunctionModel(stream_function=second), _pack(), store, "en-US").respond(
        "I need a moment."
    )
    assert "tool-call" in received and "tool-return" in received
    assert sum(kind == "user-prompt" for kind in received) == 3


def test_tool_budget_rejects_twenty_fifth_call_without_commit(tmp_path) -> None:
    async def stream(_messages: list[Any], _info: Any):
        yield {
            index: DeltaToolCall(
                name="retrieve_case_context",
                json_args=json.dumps({"query": f"query {index}"}),
                tool_call_id=f"lookup-{index}",
            )
            for index in range(25)
        }

    store = MemoryStore(tmp_path)
    with pytest.raises(UsageLimitExceeded, match="tool_calls_limit of 24"):
        ChatSession(FunctionModel(stream_function=stream), _pack(), store, "en-US").respond(
            "Help me understand this."
        )
    assert store.session_transcript(store.active_session().id) == ""  # type: ignore[union-attr]


def test_respond_async_streams_commits_usage_and_prefers_real_input_tokens(
    tmp_path: Path,
) -> None:
    assert TurnResult is ChatTurn

    class UsageStream(StreamedResponse):
        async def _get_event_iterator(self):
            self._usage = RequestUsage(
                input_tokens=4_321,
                output_tokens=123,
                cache_read_tokens=2_000,
                cache_write_tokens=500,
            )
            for event in self._parts_manager.handle_text_delta(
                vendor_part_id="text", content="Async reply."
            ):
                yield event

        @property
        def model_name(self) -> str:
            return "fake-usage-model"

        @property
        def provider_name(self) -> str:
            return "fake"

        @property
        def provider_url(self) -> str:
            return "https://fake.test"

        @property
        def timestamp(self) -> datetime:
            return datetime.now(UTC)

    class UsageModel(Model):
        @property
        def model_name(self) -> str:
            return "fake-usage-model"

        @property
        def system(self) -> str:
            return "function"

        async def request(self, messages, model_settings, model_request_parameters):
            raise NotImplementedError

        @asynccontextmanager
        async def request_stream(
            self,
            messages,
            model_settings,
            model_request_parameters: ModelRequestParameters,
            run_context=None,
        ):
            yield UsageStream(model_request_parameters=model_request_parameters)

    store = MemoryStore(tmp_path)
    events: list[TurnStreamEvent] = []
    committed: list[ChatTurn] = []
    chat = ChatSession(UsageModel(), _pack(), store, "en-US")

    turn = asyncio.run(
        chat.respond_async(
            "Hello asynchronously.",
            on_stream=events.append,
            on_commit=committed.append,
        )
    )

    assert turn.text == "Async reply."
    assert committed == [turn]
    assert any(
        event.kind is TurnStreamKind.REPLY and event.text == "Async reply." for event in events
    )
    assert turn.input_tokens == 4_321
    assert turn.output_tokens == 123
    assert turn.cache_read_tokens == 2_000
    assert turn.cache_write_tokens == 500
    assert turn.cost_usd is None  # Unknown/function model never raises on cost estimation
    active = store.active_session()
    assert active is not None
    assert active.last_context_tokens == 4_321


def test_respond_async_cancellation_leaves_store_unchanged(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path)

    # 1. Pre-cancelled token never writes a session or turn.
    pre = CancellationToken()
    pre.cancel()
    chat = ChatSession(
        FunctionModel(stream_function=lambda *_: _never_yield()), _pack(), store, "en-US"
    )
    with pytest.raises(RunCancelled):
        asyncio.run(chat.respond_async("Should not run.", cancellation_token=pre))
    assert store.list_sessions() == []
    assert chat.failed_text is None

    # 2. Mid-stream CancellationToken cancellation commits zero partial writes.
    token = CancellationToken()

    async def cancel_mid_stream(messages: list[Any], _info: Any):
        if not _has_tool_return(messages):
            yield _record_user_report_call()
            return
        yield "Partial "
        token.cancel()
        await asyncio.sleep(0.05)
        yield "never finished"

    chat2 = ChatSession(FunctionModel(stream_function=cancel_mid_stream), _pack(), store, "en-US")
    with pytest.raises(RunCancelled):
        asyncio.run(chat2.respond_async("I feel pressure at work.", cancellation_token=token))
    assert store.list_claims() == []
    active = store.active_session()
    assert active is not None
    assert store.session_transcript(active.id) == ""
    assert chat2.failed_text is None

    # 3. External asyncio.Task cancellation also commits zero partial writes and propagates cleanly.
    async def slow_stream(_messages: list[Any], _info: Any):
        yield "Starting..."
        await asyncio.sleep(10)

    async def run_and_cancel_task() -> None:
        chat3 = ChatSession(FunctionModel(stream_function=slow_stream), _pack(), store, "en-US")
        task = asyncio.create_task(chat3.respond_async("Interrupt me."))
        await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(run_and_cancel_task())
    assert store.list_claims() == []
    assert store.session_transcript(active.id) == ""


async def _never_yield():
    if False:  # pragma: no cover
        yield ""


def test_estimate_cost_usd_computes_known_models_and_never_raises_on_unknown() -> None:
    from pydantic_ai.usage import RunUsage

    from filo.chat import _estimate_cost_usd

    usage = RunUsage(input_tokens=1_000, output_tokens=200)
    known = _estimate_cost_usd(usage, "openai:gpt-4o")
    assert known is not None and known > 0
    assert _estimate_cost_usd(usage, "local:unknown-gguf") is None
    assert _estimate_cost_usd(usage, "test") is None
    assert _estimate_cost_usd(usage, "ollama:deepseek-r1") is None
    assert _estimate_cost_usd(usage, "codex:gpt-6.2-sol") is None
    assert _estimate_cost_usd(usage, "openai-codex:gpt-6.2-sol") is None
    assert _estimate_cost_usd(usage, "local:gpt-4o") is None

    from pydantic_ai.models.ollama import OllamaModel
    from pydantic_ai.models.openai import OpenAIChatModel
    from pydantic_ai.providers.ollama import OllamaProvider
    from pydantic_ai.providers.openai import OpenAIProvider

    ollama = OllamaModel(
        "deepseek-r1", provider=OllamaProvider(base_url="http://localhost:11434/v1")
    )
    assert _estimate_cost_usd(usage, ollama) is None

    local_loopback = OpenAIChatModel(
        "gpt-4o", provider=OpenAIProvider(base_url="http://127.0.0.1:8080/v1", api_key="local")
    )
    assert _estimate_cost_usd(usage, local_loopback) is None

    local_lan = OpenAIChatModel(
        "gpt-4o", provider=OpenAIProvider(base_url="http://rig.local:8080/v1", api_key="local")
    )
    assert _estimate_cost_usd(usage, local_lan) is None

    cloud_openai = OpenAIChatModel("gpt-4o", provider=OpenAIProvider(api_key="sk-test"))
    cloud_cost = _estimate_cost_usd(usage, cloud_openai)
    assert cloud_cost is not None and cloud_cost > 0
    assert _estimate_cost_usd(usage, cloud_openai, configured_model="local:gpt-4o") is None
    assert _estimate_cost_usd(usage, cloud_openai, configured_model="ollama:qwen3:8b") is None
    assert _estimate_cost_usd(usage, cloud_openai, configured_model="codex:gpt-6.2-sol") is None

    class StubCodexModel:
        system = "openai-codex"
        model_name = "gpt-6.2-sol"

    assert _estimate_cost_usd(usage, StubCodexModel()) is None  # type: ignore[arg-type]
