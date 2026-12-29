import json
import ssl
import threading
import time
from importlib import metadata
from pathlib import Path
from typing import Any

import httpx2
import pytest
from pydantic_ai.exceptions import ModelAuthenticationError

from filo.chat import ChatTurn, TurnStreamEvent, TurnStreamKind, crisis_resources
from filo.failures import session_model_name
from filo.memory import InterventionState, MemoryKind, MemoryMode, MemoryStore, UserReport
from filo.telegram import (
    TOOL_TRACE_LIMIT,
    TelegramBot,
    TelegramChannel,
    TelegramError,
    _format_tool_event,
    _safe_rich_markdown,
    split_message,
)


class FakeBot:
    def __init__(self, updates: list[list[dict[str, Any]]] | None = None) -> None:
        self.messages: list[tuple[int, str]] = []
        self.updates = iter(updates or [])
        self.poll_calls: list[tuple[int | None, int]] = []
        self.deleted_webhook = False
        self.commands_set = False
        self.typing: list[int] = []
        self.interface: int | None = None
        self.message_drafts: list[tuple[int, int, str]] = []
        self.rich_drafts: list[tuple[int, int, str]] = []
        self.rich_messages: list[tuple[int, str]] = []
        self.closed = False

    def close(self) -> None:
        self.closed = True

    def get_me(self) -> dict[str, str]:
        return {"username": "test_filo_bot"}

    def delete_webhook(self) -> None:
        self.deleted_webhook = True

    def configure_interface(self, chat_id: int) -> None:
        self.commands_set = True
        self.interface = chat_id

    def get_updates(self, offset: int | None, timeout: int = 30) -> list[dict[str, Any]]:
        self.poll_calls.append((offset, timeout))
        try:
            return next(self.updates)
        except StopIteration as error:
            raise KeyboardInterrupt from error

    def send_message(self, chat_id: int, text: str) -> None:
        self.messages.append((chat_id, text))

    def send_typing(self, chat_id: int) -> None:
        self.typing.append(chat_id)

    def send_message_draft(self, chat_id: int, draft_id: int, text: str) -> None:
        self.message_drafts.append((chat_id, draft_id, text))

    def send_rich_message_draft(self, chat_id: int, draft_id: int, text: str) -> None:
        self.rich_drafts.append((chat_id, draft_id, text))

    def send_rich_message(self, chat_id: int, text: str) -> None:
        self.rich_messages.append((chat_id, text))


class FakeSession:
    def __init__(self) -> None:
        self.received: list[str] = []
        self.end_calls = 0
        self.memory_mode = MemoryMode.STANDARD
        self.locale = "en-US"

    def respond(
        self, text: str, *, on_event: object | None = None, on_commit: object | None = None
    ) -> ChatTurn:
        self.received.append(text)
        reply = f"reply: {text}"
        if on_event:
            on_event(TurnStreamEvent(TurnStreamKind.REPLY, reply))  # type: ignore[operator]
        return _committed(ChatTurn(reply), on_commit)

    def end(self) -> None:
        self.end_calls += 1
        return None


def _committed(turn: ChatTurn, on_commit: object | None) -> ChatTurn:
    if on_commit:
        on_commit(turn)  # type: ignore[operator]
    return turn


def private_update(
    update_id: int, user_id: int, text: str, *, date: int | None = None
) -> dict[str, Any]:
    message: dict[str, Any] = {
        "from": {"id": user_id},
        "chat": {"id": user_id, "type": "private"},
        "text": text,
    }
    if date is not None:
        message["date"] = date
    return {
        "update_id": update_id,
        "message": message,
    }


def test_channel_ignores_groups_and_users_outside_allowlist(tmp_path: Path) -> None:
    bot = FakeBot()
    session = FakeSession()
    channel = TelegramChannel(bot, session, MemoryStore(tmp_path), 42)  # type: ignore[arg-type]
    group = private_update(1, 42, "secret")
    group["message"]["chat"]["type"] = "group"

    assert channel.process_update(group) is False
    assert channel.process_update(private_update(2, 99, "secret")) is False
    assert bot.messages == []
    assert session.received == []


def test_channel_explains_unsupported_media_without_model(tmp_path: Path) -> None:
    bot = FakeBot()
    session = FakeSession()
    channel = TelegramChannel(bot, session, MemoryStore(tmp_path), 42)  # type: ignore[arg-type]
    update = private_update(1, 42, "placeholder")
    del update["message"]["text"]
    update["message"]["photo"] = [{"file_id": "opaque"}]

    assert channel.process_update(update) is True
    assert bot.messages == [
        (42, "I can only read and archive text. This content was not processed.")
    ]
    assert session.received == []


def test_channel_requires_separate_consent_then_uses_shared_session(
    tmp_path: Path,
) -> None:
    bot = FakeBot()
    session = FakeSession()
    store = MemoryStore(tmp_path)
    store_state = store.load_app_state()
    store_state.consent_version = "alpha-2"
    store.save_app_state(store_state)
    channel = TelegramChannel(bot, session, store, 42)  # type: ignore[arg-type]

    channel.process_update(private_update(1, 42, "Hello"))
    assert "/consent I UNDERSTAND" in bot.messages[-1][1]
    assert "Filo is experimental AI" in bot.messages[-1][1]
    assert "at least 18" in bot.messages[-1][1]
    assert "output can be wrong" in bot.messages[-1][1]
    assert "separate bounded case-data envelope" in bot.messages[-1][1]
    assert "not end-to-end encrypted" in bot.messages[-1][1]
    assert session.received == []

    channel.process_update(private_update(2, 42, "/consent I UNDERSTAND"))
    assert store.load_app_state().telegram_consent_version == "alpha-5"

    channel.process_update(private_update(3, 42, "/start"))
    assert "already recorded" in bot.messages[-1][1]

    channel.process_update(private_update(4, 42, "I feel stuck"))
    assert session.received == ["I feel stuck"]
    assert bot.rich_messages[-1] == (42, "reply: I feel stuck")
    assert bot.rich_drafts[-1][0] == 42
    assert bot.rich_drafts[-1][1] > 0
    assert bot.rich_drafts[-1][2] == "reply: I feel stuck"
    assert all(chat == 42 for chat in bot.typing)


def test_crisis_command_answers_before_consent_without_model_or_archive(
    tmp_path: Path,
) -> None:
    bot = FakeBot()
    session = FakeSession()
    session.locale = "it-IT"
    store = MemoryStore(tmp_path)
    channel = TelegramChannel(bot, session, store, 42)  # type: ignore[arg-type]

    assert channel.process_update(private_update(1, 42, "/crisis")) is True

    assert bot.messages == [(42, crisis_resources("it-IT"))]
    assert bot.typing == []
    assert session.received == []
    assert store.list_sessions() == []
    assert store.load_app_state().telegram_consent_version is None


def test_model_failure_points_to_the_crisis_command(tmp_path: Path) -> None:
    class FailingSession(FakeSession):
        def respond(
            self, text: str, *, on_event: object | None = None, on_commit: object | None = None
        ) -> ChatTurn:
            self.received.append(text)
            raise RuntimeError("provider unavailable")

    bot = FakeBot()
    session = FailingSession()
    store = MemoryStore(tmp_path)
    channel = TelegramChannel(bot, session, store, 42)  # type: ignore[arg-type]
    channel.process_update(private_update(1, 42, "/consent I UNDERSTAND"))

    channel.process_update(private_update(2, 42, "I am not safe"))
    assert "/crisis" in bot.messages[-1][1]

    channel.process_update(private_update(3, 42, "/crisis"))
    assert bot.messages[-1] == (42, crisis_resources("en-US"))
    assert session.received == ["I am not safe"]


def test_run_persists_update_watermark_after_dispatch(tmp_path: Path) -> None:
    update = private_update(7, 42, "/start")
    bot = FakeBot([[update, update]])
    channel = TelegramChannel(
        bot,
        FakeSession(),
        MemoryStore(tmp_path),
        42,  # type: ignore[arg-type]
    )

    with pytest.raises(KeyboardInterrupt):
        channel.run()

    assert bot.deleted_webhook is True
    assert bot.commands_set is True
    assert bot.interface == 42
    assert len(bot.messages) == 1
    assert channel.store.load_app_state().telegram_update_offset == 8


def test_run_queues_delivery_and_retries_without_reprocessing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class FailingDeliveryBot(FakeBot):
        failures = 1

        def send_message(self, chat_id: int, text: str) -> None:
            if self.failures:
                self.failures -= 1
                raise TelegramError("rate limited", error_code=429, retry_after=7)
            super().send_message(chat_id, text)

    bot = FailingDeliveryBot([[private_update(7, 42, "/start")], []])
    store = MemoryStore(tmp_path)
    sleeps: list[int] = []
    monkeypatch.setattr("filo.telegram.time.sleep", sleeps.append)
    channel = TelegramChannel(bot, FakeSession(), store, 42)  # type: ignore[arg-type]

    with pytest.raises(KeyboardInterrupt):
        channel.run()

    state = store.load_app_state()
    assert state.telegram_update_offset == 8
    assert store.list_telegram_output() == []
    assert sleeps == [7]
    assert len(bot.messages) == 1


def test_split_message_preserves_content_with_telegram_safe_chunks() -> None:
    text = ("word " * 1_100).strip()

    chunks = split_message(text)

    assert len(chunks) == 2
    assert all(len(chunk) <= 4_000 for chunk in chunks)
    assert " ".join(chunks) == text


def test_transparency_commands_show_status_memory_case_and_privacy(
    tmp_path: Path,
) -> None:
    bot = FakeBot()
    session = FakeSession()
    store = MemoryStore(tmp_path)
    state = store.load_app_state()
    state.telegram_consent_version = "alpha-5"
    state.embedding_model = "sentence-transformers:test"
    store.save_app_state(state)
    active = store.start_session()
    message_id = store.save_turn(active, "I avoid calls", "What happens?", [])
    item = store.add_user_reports(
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
    formulation = store.load_formulation()
    formulation.presenting_concerns = [item.content]
    formulation.evidence = {"presenting_concerns": [item.id]}
    store.save_formulation(formulation)
    channel = TelegramChannel(bot, session, store, 42)  # type: ignore[arg-type]
    transcript_before = store.session_transcript(active.id)

    for update_id, command in enumerate(("/status", "/memory", "/case", "/privacy"), start=1):
        assert channel.process_update(private_update(update_id, 42, command)) is True

    output = "\n".join(message for _, message in bot.messages)
    assert "Active memory: 1 items" in output
    assert f"{item.id} · pattern · user_statement" in output
    assert f"[evidence: {item.id}]" in output
    assert f"Evidence: {message_id}: I avoid calls" in output
    assert "Telegram receives messages" in output
    assert "not end-to-end encrypted" in output
    assert "Local deletion cannot remove provider" in output
    assert (
        "Agent tool inputs and outputs are retained in encrypted history and shown when /debug"
        in output
    )
    assert "Internal prompts, tokens, and private reasoning are not shown" in output
    assert session.received == []
    assert store.session_transcript(active.id) == transcript_before
    assert "/status" not in store.session_transcript(active.id)


def test_memory_command_is_paginated(tmp_path: Path) -> None:
    bot = FakeBot()
    store = MemoryStore(tmp_path)
    state = store.load_app_state()
    state.telegram_consent_version = "alpha-5"
    store.save_app_state(state)
    session = store.start_session()
    for index in range(12):
        message_id = store.save_turn(session, f"fact {index}", "ok", [])
        store.add_user_reports(
            [
                UserReport(
                    kind=MemoryKind.PATTERN,
                    content=f"fact {index}",
                    evidence_quote=f"fact {index}",
                )
            ],
            message_id,
            f"fact {index}",
        )
    channel = TelegramChannel(bot, FakeSession(), store, 42)  # type: ignore[arg-type]

    channel.process_update(private_update(1, 42, "/memory 2"))

    assert "page 2/2" in bot.messages[-1][1]
    assert bot.messages[-1][1].count(" · pattern · user_statement") == 2


def test_normal_turn_discloses_committed_memory_change(tmp_path: Path) -> None:
    bot = FakeBot()
    store = MemoryStore(tmp_path)
    state = store.load_app_state()
    state.telegram_consent_version = "alpha-5"
    state.debug_mode = True
    store.save_app_state(state)
    active = store.start_session()

    class RecordingSession(FakeSession):
        def respond(
            self, text: str, *, on_event: object | None = None, on_commit: object | None = None
        ) -> ChatTurn:
            message_id = store.save_turn(active, text, "Understood.", [])
            store.add_user_reports(
                [
                    UserReport(
                        kind=MemoryKind.PATTERN,
                        content=text,
                        evidence_quote=text,
                    )
                ],
                message_id,
                text,
            )
            if on_event:
                on_event(  # type: ignore[operator]
                    TurnStreamEvent(TurnStreamKind.REPLY, "Understood.")
                )
            return _committed(ChatTurn("Understood."), on_commit)

    channel = TelegramChannel(bot, RecordingSession(), store, 42)  # type: ignore[arg-type]

    channel.process_update(private_update(1, 42, "I work from home"))

    assert bot.rich_messages[-1] == (42, "Understood.")
    assert "THIS TURN'S RECORD" in bot.messages[-1][1]
    assert "Saved pattern: I work from home" in bot.messages[-1][1]


def test_forgotten_claim_is_disclosed_by_id_without_its_content(tmp_path: Path) -> None:
    bot = FakeBot()
    store = MemoryStore(tmp_path)
    state = store.load_app_state()
    state.telegram_consent_version = "alpha-5"
    state.debug_mode = True
    store.save_app_state(state)
    active = store.start_session()
    text = "my brother crashed the boat"
    message_id = store.save_turn(active, text, "Understood.", [])
    claim = store.add_user_reports(
        [UserReport(kind=MemoryKind.PATTERN, content=text, evidence_quote=text)],
        message_id,
        text,
    )[0]

    class ForgettingSession(FakeSession):
        def respond(
            self, text: str, *, on_event: object | None = None, on_commit: object | None = None
        ) -> ChatTurn:
            request_id = store.save_turn(active, text, "Done.", [])
            store.forget_content(["my brother crashed the boat"], "forget", request_id, text)
            return _committed(ChatTurn("Done."), on_commit)

    channel = TelegramChannel(bot, ForgettingSession(), store, 42)  # type: ignore[arg-type]

    channel.process_update(private_update(1, 42, "Please forget the boat thing"))

    assert bot.rich_messages[-1] == (42, "Done.")
    assert f"Memory forgotten [{claim.id}]" in bot.messages[-1][1]
    assert "brother" not in bot.messages[-1][1]


def _consented(store: MemoryStore) -> MemoryStore:
    state = store.load_app_state()
    state.telegram_consent_version = "alpha-5"
    store.save_app_state(state)
    return store


def test_normal_turn_sends_tool_input_and_output_before_reply(tmp_path: Path) -> None:
    bot = FakeBot()
    store = MemoryStore(tmp_path)
    state = store.load_app_state()
    state.telegram_consent_version = "alpha-5"
    state.debug_mode = True
    store.save_app_state(state)

    class ToolSession(FakeSession):
        def respond(
            self, text: str, *, on_event: object | None = None, on_commit: object | None = None
        ) -> ChatTurn:
            self.received.append(text)
            assert on_event is not None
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
            return _committed(
                ChatTurn(
                    "Done.",
                    tool_trace=(
                        'TOOL INPUT · record_user_reports\n{"content": "detail"}\n\n'
                        'TOOL OUTPUT · record_user_reports · success\n{"staged": 1}'
                    ),
                ),
                on_commit,
            )

    channel = TelegramChannel(bot, ToolSession(), store, 42)  # type: ignore[arg-type]

    channel.process_update(private_update(1, 42, "Remember this"))

    assert bot.messages == [
        (42, 'TOOL INPUT · record_user_reports\n{"content": "detail"}'),
        (42, 'TOOL OUTPUT · record_user_reports · success\n{"staged": 1}'),
    ]
    assert bot.rich_messages == [(42, "Done.")]


def test_bot_configures_commands_only_for_allowlisted_chat(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bot = TelegramBot("token")
    calls: list[tuple[str, dict[str, Any]]] = []
    monkeypatch.setattr(
        bot,
        "_call",
        lambda method, payload: calls.append((method, payload)),
    )

    bot.configure_interface(42)

    assert calls[0] == ("deleteMyCommands", {})
    commands = calls[1][1]
    assert commands["scope"] == {"type": "chat", "chat_id": 42}
    assert {item["command"] for item in commands["commands"]} == {
        "start",
        "help",
        "crisis",
        "status",
        "case",
        "memory",
        "sessions",
        "interventions",
        "privacy",
        "recap",
        "wellbeing",
        "debug",
        "retry",
        "end",
    }
    assert calls[2][0] == "setMyDescription"
    assert "PRIVACY.md" in calls[2][1]["description"]
    assert calls[3][0] == "setMyShortDescription"
    assert len(calls[3][1]["short_description"]) <= 120
    assert "Not therapy" in calls[3][1]["short_description"]


def test_bot_short_description_rejection_is_non_fatal() -> None:
    seen: list[str] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        method = request.url.path.rsplit("/", 1)[-1]
        seen.append(method)
        if method == "setMyShortDescription":
            return httpx2.Response(
                400, json={"ok": False, "error_code": 400, "description": "Bad Request"}
            )
        return httpx2.Response(200, json={"ok": True, "result": True})

    with TelegramBot("token", transport=httpx2.MockTransport(handler)) as bot:
        bot.configure_interface(42)

    assert seen == [
        "deleteMyCommands",
        "setMyCommands",
        "setMyDescription",
        "setMyShortDescription",
    ]


def test_bot_uses_native_rich_draft_without_can_stop_and_final_message(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bot = TelegramBot("token")
    calls: list[tuple[str, dict[str, Any]]] = []
    monkeypatch.setattr(
        bot,
        "_call",
        lambda method, payload: calls.append((method, payload)),
    )

    bot.send_rich_message_draft(42, 7, "**Partial**")
    bot.send_rich_message(42, "**Complete**")
    bot.close()

    assert calls == [
        (
            "sendRichMessageDraft",
            {
                "chat_id": 42,
                "draft_id": 7,
                "rich_message": {"markdown": "**Partial**"},
            },
        ),
        (
            "sendRichMessage",
            {"chat_id": 42, "rich_message": {"markdown": "**Complete**"}},
        ),
    ]
    assert "can_stop" not in calls[0][1]


def test_bot_preserves_retry_after_from_telegram() -> None:
    def handler(_request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(
            429,
            json={
                "ok": False,
                "error_code": 429,
                "description": "Too Many Requests",
                "parameters": {"retry_after": 6},
            },
        )

    with (
        TelegramBot("token", transport=httpx2.MockTransport(handler)) as bot,
        pytest.raises(TelegramError) as raised,
    ):
        bot.get_me()

    assert raised.value.error_code == 429
    assert raised.value.retry_after == 6
    assert not raised.value.fatal


def test_bot_reuses_pooled_httpx2_client_sets_dynamic_user_agent_and_closes() -> None:
    requests: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        method = request.url.path.rsplit("/", 1)[-1]
        if method == "getMe":
            return httpx2.Response(200, json={"ok": True, "result": {"username": "filo_bot"}})
        if method == "getUpdates":
            return httpx2.Response(200, json={"ok": True, "result": []})
        return httpx2.Response(200, json={"ok": True, "result": True})

    bot = TelegramBot("12345:secret-token", transport=httpx2.MockTransport(handler))
    client_before = bot._client
    with bot:
        assert bot.get_me() == {"username": "filo_bot"}
        assert bot.get_updates(offset=10, timeout=5) == []
        bot.send_message(42, "hello")
        assert bot._client is client_before
        assert not bot._client.is_closed

    assert bot._client.is_closed
    expected_ua = f"filo-cli/{metadata.version('filo-cli')}"
    assert [req.headers.get("user-agent") for req in requests] == [expected_ua] * 3
    updates_payload = json.loads(requests[1].content)
    assert updates_payload["allowed_updates"] == ["message", "stopped_message_generation"]
    with pytest.raises(TelegramError, match="closed"):
        bot.get_me()


@pytest.mark.parametrize(
    ("outcome", "expected_code", "expected_fatal", "expected_retry"),
    [
        (
            httpx2.ConnectError("failed https://api.telegram.org/botSUPER_SECRET_TOKEN/getMe"),
            None,
            False,
            None,
        ),
        (
            httpx2.ReadTimeout("timed out on https://api.telegram.org/botSUPER_SECRET_TOKEN/getMe"),
            None,
            False,
            None,
        ),
        (
            httpx2.RemoteProtocolError("incomplete read SUPER_SECRET_TOKEN"),
            None,
            False,
            None,
        ),
        (
            ssl.SSLError("TLS handshake failed SUPER_SECRET_TOKEN"),
            None,
            False,
            None,
        ),
        (
            ConnectionResetError(104, "reset SUPER_SECRET_TOKEN"),
            None,
            False,
            None,
        ),
        (
            httpx2.Response(200, content=b'{"ok": tr'),
            None,
            False,
            None,
        ),
        (
            httpx2.Response(
                401,
                json={
                    "ok": False,
                    "error_code": 401,
                    "description": "Unauthorized for SUPER_SECRET_TOKEN",
                },
            ),
            401,
            True,
            None,
        ),
        (
            httpx2.Response(
                404,
                json={"ok": False, "error_code": 404, "description": "Not Found"},
            ),
            404,
            True,
            None,
        ),
        (
            httpx2.Response(
                400,
                json={"ok": False, "error_code": 400, "description": "Bad Request"},
            ),
            400,
            True,
            None,
        ),
        (
            httpx2.Response(
                403,
                json={"ok": False, "error_code": 403, "description": "Forbidden"},
            ),
            403,
            True,
            None,
        ),
        (
            httpx2.Response(
                408,
                json={"ok": False, "error_code": 408, "description": "Request Timeout"},
            ),
            408,
            False,
            None,
        ),
        (
            httpx2.Response(429, headers={"Retry-After": "9"}, content=b"Too Many Requests"),
            429,
            False,
            9,
        ),
        (
            httpx2.Response(
                502,
                json={"ok": False, "error_code": 502, "description": "Bad Gateway"},
            ),
            502,
            False,
            None,
        ),
    ],
)
def test_bot_wraps_errors_without_leaking_token(
    outcome: BaseException | httpx2.Response,
    expected_code: int | None,
    expected_fatal: bool,
    expected_retry: int | None,
) -> None:
    token = "SUPER_SECRET_TOKEN"

    def handler(_request: httpx2.Request) -> httpx2.Response:
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    with (
        TelegramBot(token, transport=httpx2.MockTransport(handler)) as bot,
        pytest.raises(TelegramError) as raised,
    ):
        bot.get_me()

    error = raised.value
    assert token not in str(error)
    assert token not in repr(error)
    assert error.__cause__ is None
    assert error.error_code == expected_code
    assert error.fatal is expected_fatal
    assert error.retry_after == expected_retry


def test_channel_throttles_streamed_drafts_with_one_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bot = FakeBot()
    store = MemoryStore(tmp_path)
    state = store.load_app_state()
    state.telegram_consent_version = "alpha-5"
    store.save_app_state(state)

    class StreamingSession(FakeSession):
        def respond(
            self, text: str, *, on_event: object | None = None, on_commit: object | None = None
        ) -> ChatTurn:
            assert on_event is not None
            for partial in ("**One", "**One two", "**One two three**"):
                on_event(  # type: ignore[operator]
                    TurnStreamEvent(TurnStreamKind.REPLY, partial)
                )
            return _committed(ChatTurn("**One two three**"), on_commit)

    times = iter((1.0, 1.1, 1.3))
    monkeypatch.setattr("filo.telegram.time.monotonic", lambda: next(times))
    monkeypatch.setattr("filo.telegram.secrets.randbits", lambda _: 99)
    channel = TelegramChannel(bot, StreamingSession(), store, 42)  # type: ignore[arg-type]

    channel.process_update(private_update(1, 42, "Stream this"))

    assert bot.rich_drafts == [
        (42, 99, "**One"),
        (42, 99, "**One two three**"),
    ]
    assert bot.rich_messages == [(42, "**One two three**")]


def test_channel_bounds_rejected_draft_to_plain_message_limit(tmp_path: Path) -> None:
    bot = FakeBot()
    store = MemoryStore(tmp_path)
    state = store.load_app_state()
    state.telegram_consent_version = "alpha-5"
    store.save_app_state(state)

    class LongDraftSession(FakeSession):
        def respond(
            self, text: str, *, on_event: object | None = None, on_commit: object | None = None
        ) -> ChatTurn:
            assert on_event is not None
            on_event(TurnStreamEvent(TurnStreamKind.REPLY, "x" * 5_000))  # type: ignore[operator]
            return _committed(ChatTurn("Done."), on_commit)

    channel = TelegramChannel(bot, LongDraftSession(), store, 42)  # type: ignore[arg-type]
    channel.process_update(private_update(1, 42, "Stream this"))

    assert len(bot.rich_drafts[0][2]) == 4_000
    assert bot.rich_messages == [(42, "Done.")]


def test_channel_rate_limits_draft_attempts_after_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class RateLimitedDraftBot(FakeBot):
        def __init__(self) -> None:
            super().__init__()
            self.draft_attempts: list[tuple[int, int, str]] = []

        def send_rich_message_draft(self, chat_id: int, draft_id: int, text: str) -> None:
            self.draft_attempts.append((chat_id, draft_id, text))
            raise TelegramError("rate limited", error_code=429, retry_after=5)

    class StreamingSession(FakeSession):
        def respond(
            self, text: str, *, on_event: object | None = None, on_commit: object | None = None
        ) -> ChatTurn:
            assert on_event is not None
            for partial in ("One", "One two", "One two three", "One two three four"):
                on_event(TurnStreamEvent(TurnStreamKind.REPLY, partial))  # type: ignore[operator]
            return _committed(ChatTurn("Done."), on_commit)

    bot = RateLimitedDraftBot()
    store = MemoryStore(tmp_path)
    state = store.load_app_state()
    state.telegram_consent_version = "alpha-5"
    store.save_app_state(state)
    times = iter((1.0, 1.1, 1.3, 6.1))
    monkeypatch.setattr("filo.telegram.time.monotonic", lambda: next(times))
    channel = TelegramChannel(bot, StreamingSession(), store, 42)  # type: ignore[arg-type]

    channel.process_update(private_update(1, 42, "Stream this"))

    assert [attempt[2] for attempt in bot.draft_attempts] == [
        "One",
        "One two three four",
    ]


def test_channel_uses_plain_delivery_for_unsafe_markdown(tmp_path: Path) -> None:
    bot = FakeBot()
    store = MemoryStore(tmp_path)
    state = store.load_app_state()
    state.telegram_consent_version = "alpha-5"
    store.save_app_state(state)

    class UnsafeSession(FakeSession):
        def respond(
            self, text: str, *, on_event: object | None = None, on_commit: object | None = None
        ) -> ChatTurn:
            reply = "![remote image](https://example.com/image.png)"
            assert on_event is not None
            on_event(TurnStreamEvent(TurnStreamKind.REPLY, reply))  # type: ignore[operator]
            return _committed(ChatTurn(reply), on_commit)

    channel = TelegramChannel(bot, UnsafeSession(), store, 42)  # type: ignore[arg-type]

    channel.process_update(private_update(1, 42, "Show something"))

    assert bot.rich_drafts == []
    assert bot.message_drafts[0][2].startswith("![remote image]")
    assert bot.rich_messages == []
    assert bot.messages[-1][1].startswith("![remote image]")


def test_channel_falls_back_to_plain_only_for_rejected_rich_format(
    tmp_path: Path,
) -> None:
    class RejectedRichBot(FakeBot):
        def send_rich_message(self, chat_id: int, text: str) -> None:
            raise TelegramError("bad rich format", error_code=400)

    bot = RejectedRichBot()
    store = MemoryStore(tmp_path)
    state = store.load_app_state()
    state.telegram_consent_version = "alpha-5"
    store.save_app_state(state)
    channel = TelegramChannel(bot, FakeSession(), store, 42)  # type: ignore[arg-type]

    channel.process_update(private_update(1, 42, "Hello"))

    assert bot.messages[-1] == (42, "reply: Hello")


def test_channel_does_not_plain_fallback_after_transient_rich_error(
    tmp_path: Path,
) -> None:
    class UnavailableRichBot(FakeBot):
        def send_rich_message(self, chat_id: int, text: str) -> None:
            raise TelegramError("rate limited", error_code=429, retry_after=5)

    bot = UnavailableRichBot()
    store = MemoryStore(tmp_path)
    state = store.load_app_state()
    state.telegram_consent_version = "alpha-5"
    store.save_app_state(state)
    channel = TelegramChannel(bot, FakeSession(), store, 42)  # type: ignore[arg-type]

    with pytest.raises(TelegramError, match="rate limited"):
        channel.process_update(private_update(1, 42, "Hello"))

    assert bot.messages == []


def test_channel_retries_missing_tool_events_separately_without_duplicates(
    tmp_path: Path,
) -> None:
    class FirstToolFailureBot(FakeBot):
        failed = False

        def send_message(self, chat_id: int, text: str) -> None:
            if not self.failed and text.startswith("TOOL INPUT"):
                self.failed = True
                raise TelegramError("temporary failure")
            super().send_message(chat_id, text)

    bot = FirstToolFailureBot()
    store = MemoryStore(tmp_path)
    state = store.load_app_state()
    state.telegram_consent_version = "alpha-5"
    state.debug_mode = True
    store.save_app_state(state)

    class ToolSession(FakeSession):
        def respond(
            self, text: str, *, on_event: object | None = None, on_commit: object | None = None
        ) -> ChatTurn:
            assert on_event is not None
            on_event(TurnStreamEvent(TurnStreamKind.TOOL_INPUT, "TOOL INPUT · test"))  # type: ignore[operator]
            on_event(TurnStreamEvent(TurnStreamKind.TOOL_OUTPUT, "TOOL OUTPUT · test"))  # type: ignore[operator]
            on_event(TurnStreamEvent(TurnStreamKind.REPLY, "Done."))  # type: ignore[operator]
            return _committed(ChatTurn("Done."), on_commit)

    channel = TelegramChannel(bot, ToolSession(), store, 42)  # type: ignore[arg-type]
    channel.process_update(private_update(1, 42, "Use a tool"))

    assert bot.messages == [
        (42, "TOOL INPUT · test"),
        (42, "TOOL OUTPUT · test"),
    ]
    assert bot.rich_messages == [(42, "Done.")]


def test_a_failing_command_is_consumed_with_a_notice_and_never_retried(tmp_path: Path) -> None:
    class FailingEnd(FakeSession):
        def end(self) -> None:
            raise RuntimeError("login required")

    bot = FakeBot()
    store = _consented(MemoryStore(tmp_path))
    channel = TelegramChannel(bot, FailingEnd(), store, 42)  # type: ignore[arg-type]

    assert channel.process_update(private_update(7, 42, "/end")) is True

    assert "Something went wrong" in bot.messages[-1][1]
    assert "login required" not in bot.messages[-1][1]
    assert store.load_app_state().telegram_update_offset == 8


def test_recap_ignores_digits_that_are_not_decimal(tmp_path: Path) -> None:
    bot = FakeBot()
    store = _consented(MemoryStore(tmp_path))
    channel = TelegramChannel(bot, FakeSession(), store, 42)  # type: ignore[arg-type]

    assert channel.process_update(private_update(1, 42, "/recap ²")) is True

    assert "Something went wrong" not in bot.messages[-1][1]
    assert store.load_app_state().telegram_update_offset == 2


def test_safe_rich_markdown_allows_comparisons_and_rejects_html_tags() -> None:
    assert _safe_rich_markdown("a <b and c > 0") is True
    assert _safe_rich_markdown("x < 5 and y > 2") is True
    assert _safe_rich_markdown("if x<y and z>0 then ok") is True
    assert _safe_rich_markdown("**bold** and _italic_ with 2 <x< 5") is True
    assert _safe_rich_markdown("x <a default value > 0") is True

    assert _safe_rich_markdown("<b>bold</b>") is False
    assert _safe_rich_markdown("<script>") is False
    assert _safe_rich_markdown('<a href="https://example.com">link</a>') is False
    assert _safe_rich_markdown('<a href="x > y">link</a>') is False
    assert _safe_rich_markdown("<img src=x onerror=alert(1)>") is False
    assert _safe_rich_markdown("<svg/onload=alert(1)>") is False
    assert _safe_rich_markdown("<img/src=x onerror=alert(1)>") is False
    assert _safe_rich_markdown("<!DOCTYPE html>") is False
    assert _safe_rich_markdown("<![CDATA[payload]]>") is False
    assert _safe_rich_markdown('<?xml version="1.0"?>') is False
    assert _safe_rich_markdown("<script async>") is False
    assert _safe_rich_markdown("<details open>") is False
    assert _safe_rich_markdown("<div hidden>") is False
    assert _safe_rich_markdown("<input disabled>") is False
    assert _safe_rich_markdown("<video autoplay muted>") is False
    assert _safe_rich_markdown("line<br/>break") is False
    assert _safe_rich_markdown("<BR />") is False
    assert _safe_rich_markdown("<tg-spoiler>secret</tg-spoiler>") is False
    assert _safe_rich_markdown("</div>") is False
    assert _safe_rich_markdown("<!-- hidden -->") is False
    assert _safe_rich_markdown("![img](https://example.com/a.png)") is False


def test_stopped_message_generation_advances_offset_without_unsupported_notice(
    tmp_path: Path,
) -> None:
    bot = FakeBot()
    session = FakeSession()
    store = _consented(MemoryStore(tmp_path))
    channel = TelegramChannel(bot, session, store, 42)  # type: ignore[arg-type]

    top_level = {
        "update_id": 10,
        "stopped_message_generation": {
            "chat": {"id": 42, "type": "private"},
            "from": {"id": 42},
        },
    }
    service_message = {
        "update_id": 11,
        "message": {
            "chat": {"id": 42, "type": "private"},
            "from": {"id": 42},
            "stopped_message_generation": {},
        },
    }

    assert channel.process_update(top_level) is True
    assert store.load_app_state().telegram_update_offset == 11
    assert channel.process_update(service_message) is True
    assert store.load_app_state().telegram_update_offset == 12
    assert bot.messages == []
    assert bot.rich_messages == []
    assert session.received == []


def _patch_burst_clock(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    now = [0.0]

    def fake_monotonic() -> float:
        return now[0]

    def fake_sleep(seconds: float) -> None:
        now[0] += max(0.0, seconds)

    monkeypatch.setattr("filo.telegram.time.monotonic", fake_monotonic)
    monkeypatch.setattr("filo.telegram.time.sleep", fake_sleep)
    return now


class TimedFakeBot(FakeBot):
    """FakeBot that delivers scheduled updates according to a fake monotonic clock."""

    def __init__(self, clock: list[float], scheduled: list[tuple[float, dict[str, Any]]]) -> None:
        super().__init__()
        self.clock = clock
        self.queue = list(scheduled)
        self.confirmed_below = 0
        self.max_long_polls = 2
        self.long_polls = 0

    def get_updates(self, offset: int | None, timeout: int = 30) -> list[dict[str, Any]]:
        self.poll_calls.append((offset, timeout))
        if offset is not None:
            self.confirmed_below = max(self.confirmed_below, offset)
        # Drop updates Telegram would have confirmed when offset > update_id.
        self.queue = [
            (when, upd) for when, upd in self.queue if upd["update_id"] >= self.confirmed_below
        ]
        ready = [upd for when, upd in self.queue if when <= self.clock[0]]
        if timeout > 0:
            self.long_polls += 1
            if not ready:
                if self.long_polls > self.max_long_polls:
                    raise KeyboardInterrupt
                return []
        return ready


def test_burst_merges_consecutive_messages_within_5s_and_keeps_uncommitted_offset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = _patch_burst_clock(monkeypatch)
    bot = TimedFakeBot(
        clock,
        [
            (0.0, private_update(10, 42, "First thought", date=1_000)),
            # Arrives at 1.3s (> 1.0s, < 2.0s debounce window) -> must still merge.
            (1.3, private_update(11, 42, "Second thought", date=1_003)),
            (1.7, private_update(12, 42, "Third thought", date=1_008)),
        ],
    )
    session = FakeSession()
    store = _consented(MemoryStore(tmp_path))
    channel = TelegramChannel(bot, session, store, 42)  # type: ignore[arg-type]

    with pytest.raises(KeyboardInterrupt):
        channel.run()

    assert session.received == ["First thought\n\nSecond thought\n\nThird thought"]
    assert store.load_app_state().telegram_update_offset == 13
    # Initial long poll, then debounce polls NEVER advance offset past first_update_id (10)
    # and always use timeout=0.
    assert bot.poll_calls[0] == (None, 30)
    debounce_polls = [call for call in bot.poll_calls[1:] if call[1] == 0]
    assert debounce_polls
    assert all(offset == 10 for offset, _timeout in debounce_polls)
    assert bot.closed is True


def test_burst_subsecond_debounce_bounds_wait_to_configured_seconds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = _patch_burst_clock(monkeypatch)
    bot = TimedFakeBot(
        clock,
        [(0.0, private_update(10, 42, "Only message", date=1_000))],
    )
    session = FakeSession()
    store = _consented(MemoryStore(tmp_path))
    channel = TelegramChannel(
        bot,
        session,
        store,
        42,  # type: ignore[arg-type]
        burst_debounce_seconds=0.3,
    )

    with pytest.raises(KeyboardInterrupt):
        channel.run()

    assert session.received == ["Only message"]
    assert clock[0] == pytest.approx(0.3)
    debounce_polls = [call for call in bot.poll_calls if call[1] == 0]
    assert debounce_polls == [(10, 0), (10, 0)]


def test_burst_does_not_merge_stale_backlog_more_than_5s_apart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = _patch_burst_clock(monkeypatch)
    bot = TimedFakeBot(
        clock,
        [
            (0.0, private_update(10, 42, "Earlier message", date=1_000)),
            (0.0, private_update(11, 42, "Later message", date=1_006)),
        ],
    )
    session = FakeSession()
    store = _consented(MemoryStore(tmp_path))
    channel = TelegramChannel(bot, session, store, 42)  # type: ignore[arg-type]

    with pytest.raises(KeyboardInterrupt):
        channel.run()

    assert session.received == ["Earlier message", "Later message"]
    assert store.load_app_state().telegram_update_offset == 12


def test_burst_does_not_merge_commands_consent_or_media_and_preserves_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = _patch_burst_clock(monkeypatch)
    photo_update: dict[str, Any] = {
        "update_id": 13,
        "message": {
            "from": {"id": 42},
            "chat": {"id": 42, "type": "private"},
            "date": 1_003,
            "photo": [{"file_id": "opaque"}],
        },
    }
    bot = TimedFakeBot(
        clock,
        [
            (0.0, private_update(10, 42, "Part one", date=1_000)),
            (0.0, private_update(11, 42, "Part two", date=1_001)),
            (0.0, private_update(12, 42, "/status", date=1_002)),
            (0.0, photo_update),
            (0.0, private_update(14, 42, "After photo", date=1_004)),
        ],
    )
    session = FakeSession()
    store = _consented(MemoryStore(tmp_path))
    channel = TelegramChannel(bot, session, store, 42)  # type: ignore[arg-type]

    with pytest.raises(KeyboardInterrupt):
        channel.run()

    assert session.received == ["Part one\n\nPart two", "After photo"]
    assert any("STATUS" in text for _, text in bot.messages)
    assert any("only read and archive text" in text for _, text in bot.messages)
    assert store.load_app_state().telegram_update_offset == 15
    # Debounce polls only run for the trailing uncommitted update 14, keeping offset at 14.
    debounce_polls = [call for call in bot.poll_calls if call[1] == 0]
    assert debounce_polls and all(offset == 14 for offset, _timeout in debounce_polls)


def test_burst_does_not_merge_unconsented_messages(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = _patch_burst_clock(monkeypatch)
    bot = TimedFakeBot(
        clock,
        [
            (0.0, private_update(1, 42, "/consent I UNDERSTAND", date=1_000)),
            (0.0, private_update(2, 42, "First message", date=1_001)),
        ],
    )
    session = FakeSession()
    store = MemoryStore(tmp_path)
    channel = TelegramChannel(bot, session, store, 42)  # type: ignore[arg-type]

    with pytest.raises(KeyboardInterrupt):
        channel.run()

    assert store.load_app_state().telegram_consent_version == "alpha-5"
    assert session.received == ["First message"]
    assert store.load_app_state().telegram_update_offset == 3


def test_burst_respects_message_limit_and_max_five_messages_without_losing_followup(
    tmp_path: Path,
) -> None:
    long_a = "a" * 2_500
    long_b = "b" * 2_000
    bot = FakeBot(
        [
            [
                private_update(1, 42, long_a, date=1_000),
                private_update(2, 42, long_b, date=1_001),
            ],
            [
                private_update(3, 42, "m1", date=2_000),
                private_update(4, 42, "m2", date=2_001),
                private_update(5, 42, "m3", date=2_002),
                private_update(6, 42, "m4", date=2_003),
                private_update(7, 42, "m5", date=2_004),
                private_update(8, 42, "m6", date=2_005),
            ],
            [],
        ]
    )
    session = FakeSession()
    store = _consented(MemoryStore(tmp_path))
    channel = TelegramChannel(
        bot,
        session,
        store,
        42,  # type: ignore[arg-type]
        burst_debounce_seconds=0.0,
    )

    with pytest.raises(KeyboardInterrupt):
        channel.run()

    assert session.received == [
        long_a,
        long_b,
        "m1\n\nm2\n\nm3\n\nm4\n\nm5",
        "m6",
    ]
    assert store.load_app_state().telegram_update_offset == 9


def test_idle_loop_invokes_consolidate_expired_if_idle_and_survives_errors(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    class IdleSession(FakeSession):
        def __init__(self) -> None:
            super().__init__()
            self.idle_calls = 0

        def consolidate_expired_if_idle(self) -> bool:
            self.idle_calls += 1
            if self.idle_calls == 1:
                raise RuntimeError("sensitive internal detail")
            return True

    bot = FakeBot([[], []])
    session = IdleSession()
    store = _consented(MemoryStore(tmp_path))
    channel = TelegramChannel(bot, session, store, 42)  # type: ignore[arg-type]

    with pytest.raises(KeyboardInterrupt):
        channel.run()

    assert session.idle_calls == 2
    output = capsys.readouterr().out
    assert "Idle session consolidation error: RuntimeError" in output
    assert "sensitive internal detail" not in output


def test_typing_indicator_stops_once_streaming_draft_begins(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("filo.telegram.TYPING_INTERVAL_SECONDS", 0.02)
    first_typing = threading.Event()
    typing_after_draft = 0
    draft_sent = threading.Event()

    class TrackingBot(FakeBot):
        def send_typing(self, chat_id: int) -> None:
            nonlocal typing_after_draft
            super().send_typing(chat_id)
            if draft_sent.is_set():
                typing_after_draft += 1
            first_typing.set()

        def send_rich_message_draft(self, chat_id: int, draft_id: int, text: str) -> None:
            super().send_rich_message_draft(chat_id, draft_id, text)
            draft_sent.set()

    class SlowStreamingSession(FakeSession):
        def respond(
            self, text: str, *, on_event: object | None = None, on_commit: object | None = None
        ) -> ChatTurn:
            assert on_event is not None
            assert first_typing.wait(timeout=1.0)
            on_event(TurnStreamEvent(TurnStreamKind.REPLY, "First chunk"))  # type: ignore[operator]
            time.sleep(0.08)
            on_event(TurnStreamEvent(TurnStreamKind.REPLY, "First chunk and more"))  # type: ignore[operator]
            return _committed(ChatTurn("First chunk and more"), on_commit)

    bot = TrackingBot()
    store = _consented(MemoryStore(tmp_path))
    channel = TelegramChannel(bot, SlowStreamingSession(), store, 42)  # type: ignore[arg-type]

    channel.process_update(private_update(1, 42, "Stream slowly"))

    assert len(bot.typing) >= 1
    assert typing_after_draft == 0
    assert bot.rich_drafts


def test_verbose_tool_trace_is_compacted_to_single_bounded_message(tmp_path: Path) -> None:
    huge_payload = json.dumps({"items": [{"summary": "x" * 200} for _ in range(30)]}, indent=2)
    raw_event = f"TOOL OUTPUT · retrieve_case_context · success\n{huge_payload}"

    compacted = _format_tool_event(raw_event)

    assert compacted.startswith("TOOL OUTPUT · retrieve_case_context · success\n")
    assert len(compacted) <= TOOL_TRACE_LIMIT
    assert "[truncated," in compacted

    short_pretty = (
        'TOOL INPUT · record_user_reports\n{\n  "reports": [\n    {"kind": "pattern"}\n  ]\n}'
    )
    assert (
        _format_tool_event(short_pretty)
        == 'TOOL INPUT · record_user_reports\n{"reports": [{"kind": "pattern"}]}'
    )

    bot = FakeBot()
    store = _consented(MemoryStore(tmp_path))
    state = store.load_app_state()
    state.debug_mode = True
    store.save_app_state(state)

    class VerboseToolSession(FakeSession):
        def respond(
            self, text: str, *, on_event: object | None = None, on_commit: object | None = None
        ) -> ChatTurn:
            assert on_event is not None
            on_event(TurnStreamEvent(TurnStreamKind.TOOL_OUTPUT, raw_event))  # type: ignore[operator]
            on_event(TurnStreamEvent(TurnStreamKind.REPLY, "Done."))  # type: ignore[operator]
            return _committed(ChatTurn("Done."), on_commit)

    channel = TelegramChannel(bot, VerboseToolSession(), store, 42)  # type: ignore[arg-type]
    channel.process_update(private_update(1, 42, "Look up history"))

    assert len(bot.messages) == 1
    assert len(bot.messages[0][1]) <= TOOL_TRACE_LIMIT
    assert bot.messages[0][1].startswith("TOOL OUTPUT · retrieve_case_context · success\n")


def test_telegram_hides_tool_calls_and_turn_records_by_default_and_debug_toggles(
    tmp_path: Path,
) -> None:
    bot = FakeBot()
    store = _consented(MemoryStore(tmp_path))
    active = store.start_session()

    class ToolAndRecordSession(FakeSession):
        def respond(
            self, text: str, *, on_event: object | None = None, on_commit: object | None = None
        ) -> ChatTurn:
            message_id = store.save_turn(active, text, "Clean reply.", [])
            store.add_user_reports(
                [UserReport(kind=MemoryKind.PATTERN, content=text, evidence_quote=text)],
                message_id,
                text,
            )
            assert on_event is not None
            on_event(TurnStreamEvent(TurnStreamKind.TOOL_INPUT, "TOOL INPUT · record_user_reports"))  # type: ignore[operator]
            on_event(
                TurnStreamEvent(TurnStreamKind.TOOL_OUTPUT, "TOOL OUTPUT · record_user_reports")
            )  # type: ignore[operator]
            on_event(TurnStreamEvent(TurnStreamKind.REPLY, "Clean reply."))  # type: ignore[operator]
            return _committed(ChatTurn("Clean reply."), on_commit)

    channel = TelegramChannel(bot, ToolAndRecordSession(), store, 42)  # type: ignore[arg-type]

    # Default (debug_mode=False): only the assistant reply is sent.
    channel.process_update(private_update(1, 42, "I often skip lunch when busy"))
    assert bot.messages == []
    assert bot.rich_messages == [(42, "Clean reply.")]

    # Toggle on via /debug and verify traces + turn record appear.
    channel.process_update(private_update(2, 42, "/debug"))
    assert "Debug mode is on" in bot.messages[-1][1]
    bot.messages.clear()
    bot.rich_messages.clear()

    channel.process_update(private_update(3, 42, "I also drink coffee too late"))
    assert any(text.startswith("TOOL INPUT") for _, text in bot.messages)
    assert any(text.startswith("TOOL OUTPUT") for _, text in bot.messages)
    assert any("THIS TURN'S RECORD" in text for _, text in bot.messages)
    assert bot.rich_messages == [(42, "Clean reply.")]

    # Explicit /debug off disables traces again; invalid arg prints usage.
    channel.process_update(private_update(4, 42, "/debug off"))
    assert "Debug mode is off" in bot.messages[-1][1]
    channel.process_update(private_update(5, 42, "/debug status"))
    assert "Debug mode is off" in bot.messages[-1][1]
    channel.process_update(private_update(6, 42, "/debug bogus"))
    assert "Usage: /debug" in bot.messages[-1][1]


def test_interventions_command_renders_if_then_plan(tmp_path: Path) -> None:
    bot = FakeBot()
    store = _consented(MemoryStore(tmp_path))
    active = store.start_session()
    message_id = store.save_turn(active, "I will try calling on Monday", "Sounds good.", [])
    store.create_intervention(
        skill="behavioral-step",
        description="Make one brief call",
        state=InterventionState.AGREED,
        linked_claim_ids=[],
        evidence_message_id=message_id,
        consent_quote="I will try calling on Monday",
        evidence_text="I will try calling on Monday",
        planned_for="Monday morning",
        if_then_plan="If I hesitate at 9am, I will send a quick text first",
        prediction="I will feel tense at first",
    )
    channel = TelegramChannel(bot, FakeSession(), store, 42)  # type: ignore[arg-type]

    assert channel.process_update(private_update(1, 42, "/interventions")) is True

    rendered = bot.messages[-1][1]
    assert "Planned for: Monday morning" in rendered
    assert "If-then plan: If I hesitate at 9am, I will send a quick text first" in rendered
    assert "Prediction: I will feel tense at first" in rendered


@pytest.mark.parametrize(
    ("model_name", "locale", "error", "expected_fragment", "forbidden_fragment"),
    [
        (
            "anthropic:claude-5",
            "en-US",
            ModelAuthenticationError("claude-5", "bad key"),
            "Anthropic API key",
            "ChatGPT",
        ),
        (
            "openai:gpt-5",
            "en-US",
            ModelAuthenticationError("gpt-5", "bad key"),
            "OpenAI API key",
            "ChatGPT",
        ),
        (
            "google-gla:gemini-2.5",
            "en-US",
            ModelAuthenticationError("gemini-2.5", "bad key"),
            "Google API key",
            "ChatGPT",
        ),
        (
            "openrouter:meta/llama",
            "en-US",
            ModelAuthenticationError("meta/llama", "bad key"),
            "OpenRouter API key",
            "ChatGPT",
        ),
        (
            "local:qwen3",
            "en-US",
            httpx2.ConnectError("refused"),
            "FILO_LOCAL_BASE_URL",
            "ChatGPT",
        ),
        (
            "ollama:llama3",
            "en-US",
            httpx2.ConnectError("refused"),
            "Ollama server",
            "ChatGPT",
        ),
        (
            "anthropic:claude-5",
            "it-IT",
            ModelAuthenticationError("claude-5", "bad key"),
            "La chiave API di Anthropic",
            "ChatGPT",
        ),
    ],
)
def test_model_failures_use_provider_and_locale_for_non_codex_models(
    tmp_path: Path,
    model_name: str,
    locale: str,
    error: Exception,
    expected_fragment: str,
    forbidden_fragment: str,
) -> None:
    class FailingProviderSession(FakeSession):
        def __init__(self) -> None:
            super().__init__()
            self.model = model_name
            self.locale = locale

        def respond(
            self, text: str, *, on_event: object | None = None, on_commit: object | None = None
        ) -> ChatTurn:
            raise error

    bot = FakeBot()
    store = _consented(MemoryStore(tmp_path))
    channel = TelegramChannel(bot, FailingProviderSession(), store, 42)  # type: ignore[arg-type]

    channel.process_update(private_update(1, 42, "Hello"))

    notice = bot.messages[-1][1]
    assert expected_fragment in notice
    assert forbidden_fragment not in notice
    assert "/crisis" in notice


def test_model_failures_resolve_provider_from_model_objects_and_saved_local_default(
    tmp_path: Path,
) -> None:
    class StubModel:
        def __init__(self, system: str, model_name: str) -> None:
            self.system = system
            self.model_name = model_name

    class FailingObjectSession(FakeSession):
        def __init__(self, model: object, error: Exception) -> None:
            super().__init__()
            self.model = model
            self._error = error

        def respond(
            self, text: str, *, on_event: object | None = None, on_commit: object | None = None
        ) -> ChatTurn:
            raise self._error

    store = _consented(MemoryStore(tmp_path))
    state = store.load_app_state()
    state.default_model = "local:qwen3"
    store.save_app_state(state)

    bot = FakeBot()
    local_channel = TelegramChannel(
        bot,
        FailingObjectSession(StubModel("openai", "qwen3"), httpx2.ConnectError("refused")),
        store,
        42,  # type: ignore[arg-type]
    )
    local_channel.process_update(private_update(1, 42, "Hi"))
    assert "FILO_LOCAL_BASE_URL" in bot.messages[-1][1]

    anthropic_channel = TelegramChannel(
        bot,
        FailingObjectSession(
            StubModel("anthropic", "claude-5"), ModelAuthenticationError("claude-5", "bad key")
        ),
        store,
        42,  # type: ignore[arg-type]
    )
    anthropic_channel.process_update(private_update(2, 42, "Hi"))
    assert "Anthropic API key" in bot.messages[-1][1]


def test_keep_typing_does_not_send_when_already_stopped(tmp_path: Path) -> None:
    bot = FakeBot()
    store = _consented(MemoryStore(tmp_path))
    channel = TelegramChannel(bot, FakeSession(), store, 42)  # type: ignore[arg-type]
    stopped = threading.Event()
    stopped.set()

    channel._keep_typing(42, stopped)

    assert bot.typing == []


def test_model_failures_preserve_ollama_tag_openrouter_variant_and_configured_local(
    tmp_path: Path,
) -> None:
    class StubModel:
        def __init__(self, system: str, model_name: str) -> None:
            self.system = system
            self.model_name = model_name

    class FailingObjectSession(FakeSession):
        def __init__(
            self,
            model: object,
            error: Exception,
            *,
            configured_model: str | None = None,
        ) -> None:
            super().__init__()
            self.model = model
            self.configured_model = configured_model
            self._error = error

        def respond(
            self, text: str, *, on_event: object | None = None, on_commit: object | None = None
        ) -> ChatTurn:
            raise self._error

    store = _consented(MemoryStore(tmp_path))
    state = store.load_app_state()
    state.default_model = "openai:gpt-5"
    store.save_app_state(state)

    bot = FakeBot()
    ollama_channel = TelegramChannel(
        bot,
        FailingObjectSession(
            StubModel("ollama", "qwen3:8b"),
            ModelAuthenticationError("qwen3:8b", "bad auth"),
        ),
        store,
        42,  # type: ignore[arg-type]
    )
    assert session_model_name(ollama_channel.session, state.default_model) == "ollama:qwen3:8b"
    ollama_channel.process_update(private_update(1, 42, "Hi"))
    assert "Ollama" in bot.messages[-1][1]
    assert "Qwen3" not in bot.messages[-1][1]

    openrouter_channel = TelegramChannel(
        bot,
        FailingObjectSession(
            StubModel("openrouter", "deepseek/deepseek-chat:free"),
            ModelAuthenticationError("deepseek/deepseek-chat:free", "bad key"),
        ),
        store,
        42,  # type: ignore[arg-type]
    )
    assert (
        session_model_name(openrouter_channel.session, state.default_model)
        == "openrouter:deepseek/deepseek-chat:free"
    )
    openrouter_channel.process_update(private_update(2, 42, "Hi"))
    assert "OpenRouter API key" in bot.messages[-1][1]
    assert "ChatGPT" not in bot.messages[-1][1]

    # --model local:foo overrides saved default_model="openai:gpt-5" via configured_model.
    local_override_channel = TelegramChannel(
        bot,
        FailingObjectSession(
            StubModel("openai", "foo"),
            httpx2.ConnectError("refused"),
            configured_model="local:foo",
        ),
        store,
        42,  # type: ignore[arg-type]
    )
    assert session_model_name(local_override_channel.session, state.default_model) == "local:foo"
    local_override_channel.process_update(private_update(3, 42, "Hi"))
    assert "FILO_LOCAL_BASE_URL" in bot.messages[-1][1]

    # Model name already prefixed with a known alias is not double-prefixed.
    prefixed_channel = TelegramChannel(
        bot,
        FailingObjectSession(
            StubModel("deepseek", "deepseek:deepseek-chat"),
            ModelAuthenticationError("deepseek-chat", "bad key"),
        ),
        store,
        42,  # type: ignore[arg-type]
    )
    assert (
        session_model_name(prefixed_channel.session, state.default_model)
        == "deepseek:deepseek-chat"
    )
    prefixed_channel.process_update(private_update(4, 42, "Hi"))
    assert "DeepSeek API key" in bot.messages[-1][1]
