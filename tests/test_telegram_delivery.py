"""Fault injection for Telegram delivery with a real conversation turn.

The model is a PydanticAI ``FunctionModel`` and the Bot API is faked at the
``httpx2.MockTransport`` boundary, so ``ChatSession``, the encrypted store,
``TelegramBot`` error wrapping, and ``TelegramChannel`` all run unmodified.
"""

import json
import sqlite3
import threading
import time
from collections import Counter
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx2
import pytest
from pydantic_ai import models
from pydantic_ai.models.function import DeltaToolCall, FunctionModel

from filo.chat import ChatSession
from filo.failures import classify
from filo.memory import (
    MemoryKind,
    MemoryMode,
    MemoryStore,
    RetentionPolicy,
    TelegramDelivery,
    UserReport,
)
from filo.protocol import ProtocolPack
from filo.telegram import (
    CONSENT_VERSION,
    TELEGRAM_SECRET,
    TelegramBot,
    TelegramChannel,
    TelegramError,
    _ConfigurationChanged,
)

models.ALLOW_MODEL_REQUESTS = False
USER_TEXT = "I work from home"
REPLY = "Working from home shapes a lot of the day."
SEND_METHODS = (
    "sendChatAction",
    "sendMessage",
    "sendMessageDraft",
    "sendRichMessage",
    "sendRichMessageDraft",
)


def _http_error(code: int, retry_after: int | None = None) -> httpx2.Response:
    body: dict[str, Any] = {"ok": False, "error_code": code, "description": "synthetic"}
    if retry_after is not None:
        body["parameters"] = {"retry_after": retry_after}
    return httpx2.Response(code, json=body)


ERRORS: dict[str, Callable[[], httpx2.Response | BaseException]] = {
    "rate_limit": lambda: _http_error(429, retry_after=2),
    "server_error": lambda: _http_error(502),
    "request_timeout": lambda: _http_error(408),
    "connection_reset": lambda: ConnectionResetError(104, "Connection reset by peer"),
    "remote_disconnected": lambda: httpx2.RemoteProtocolError("closed"),
    "read_timeout": lambda: httpx2.ReadTimeout("timed out"),
}


class FakeBotApi(httpx2.MockTransport):
    """Records Bot API calls over ``httpx2.MockTransport`` and injects one failure."""

    def __init__(self, update: dict[str, Any], polls: int = 4) -> None:
        super().__init__(self._handle)
        self.update = update
        self.polls = polls
        self.calls: Counter[str] = Counter()
        self.delivered: list[tuple[str, str]] = []
        self.requests: list[httpx2.Request] = []
        self.fail_at: tuple[str, int] | None = None
        self.error: Callable[[], httpx2.Response | BaseException] | None = None

    def _handle(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(request)
        method = request.url.path.rsplit("/", 1)[-1]
        payload = json.loads(request.content)
        self.calls[method] += 1
        if (method, self.calls[method]) == self.fail_at:
            assert self.error is not None
            outcome = self.error()
            if isinstance(outcome, BaseException):
                raise outcome
            return outcome
        result: Any = True
        if method == "getMe":
            result = {"username": "synthetic_bot"}
        elif method == "getUpdates":
            self.polls -= 1
            if self.polls < 0:
                raise KeyboardInterrupt
            offset = payload.get("offset") or 0
            result = [self.update] if offset <= self.update["update_id"] else []
        elif method == "sendMessage":
            self.delivered.append((method, payload["text"]))
        elif method == "sendRichMessage":
            self.delivered.append((method, payload["rich_message"]["markdown"]))
        return httpx2.Response(200, json={"ok": True, "result": result})


def _queued(store: MemoryStore) -> list[TelegramDelivery]:
    return [delivery for _id, delivery in store.list_telegram_output()]


def _update() -> dict[str, Any]:
    return {
        "update_id": 41,
        "message": {
            "from": {"id": 42},
            "chat": {"id": 42, "type": "private"},
            "text": USER_TEXT,
        },
    }


def _counting_model(calls: list[str], *, use_tool: bool = True) -> FunctionModel:
    async def stream(messages: list[Any], _info: Any):
        calls.append("request")
        returned = any(
            getattr(part, "part_kind", "") == "tool-return"
            for message in messages[-1:]
            for part in message.parts
        )
        if use_tool and not returned:
            yield {
                0: DeltaToolCall(
                    name="record_user_reports",
                    json_args=json.dumps(
                        {
                            "reports": [
                                {
                                    "kind": "pattern",
                                    "content": USER_TEXT,
                                    "evidence_quote": USER_TEXT,
                                }
                            ]
                        }
                    ),
                    tool_call_id="call-1",
                )
            }
        else:
            yield REPLY

    return FunctionModel(stream_function=stream)


def _channel(
    path: Path,
    model_calls: list[str],
    *,
    transport: httpx2.BaseTransport | None = None,
) -> tuple[TelegramChannel, MemoryStore]:
    store = MemoryStore(path)
    state = store.load_app_state()
    state.telegram_consent_version = CONSENT_VERSION
    state.debug_mode = True
    store.save_app_state(state)
    session = ChatSession(
        _counting_model(model_calls),
        ProtocolPack.load(Path("protocols/transdiagnostic")),
        store,
        "en-US",
    )
    return (
        TelegramChannel(TelegramBot("synthetic-token", transport=transport), session, store, 42),
        store,
    )


def _run(
    path: Path, monkeypatch: pytest.MonkeyPatch, api: FakeBotApi
) -> tuple[list[str], MemoryStore]:
    monkeypatch.setattr("filo.telegram.time.sleep", lambda _seconds: None)
    model_calls: list[str] = []
    channel, store = _channel(path, model_calls, transport=api)
    with pytest.raises(KeyboardInterrupt):
        channel.run()
    return model_calls, store


def _archived_user_messages(store: MemoryStore) -> list[str]:
    return [item["content"] for item in store.export()["messages"] if item["role"] == "user"]


def _assert_one_turn_delivered(api: FakeBotApi, model_calls: list[str], store: MemoryStore) -> None:
    assert len(model_calls) == 2  # one tool request and one final reply, never repeated
    assert _archived_user_messages(store) == [USER_TEXT]
    assert len(store.list_claims()) == 1
    state = store.load_app_state()
    assert state.telegram_update_offset == 42
    assert _queued(store) == []
    texts = [text for _method, text in api.delivered]
    assert texts.count(REPLY) == 1
    assert sum("THIS TURN'S RECORD" in text for text in texts) == 1
    assert sum(text.startswith("TOOL INPUT · record_user_reports") for text in texts) == 1
    assert sum(text.startswith("TOOL OUTPUT · record_user_reports") for text in texts) == 1


def test_baseline_turn_is_delivered_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    api = FakeBotApi(_update())

    model_calls, store = _run(tmp_path, monkeypatch, api)

    _assert_one_turn_delivered(api, model_calls, store)
    assert [method for method, _ in api.delivered][-2:] == ["sendRichMessage", "sendMessage"]


@pytest.mark.parametrize("error_name", sorted(ERRORS))
def test_failure_at_every_send_point_yields_one_turn_and_eventual_delivery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error_name: str
) -> None:
    baseline = FakeBotApi(_update())
    _run(tmp_path / "baseline", monkeypatch, baseline)
    points = [
        (method, index) for method in SEND_METHODS for index in range(1, baseline.calls[method] + 1)
    ]
    assert ("sendRichMessage", 1) in points
    assert ("sendMessage", 3) in points

    for number, point in enumerate(points):
        api = FakeBotApi(_update(), polls=5)
        api.fail_at = point
        api.error = ERRORS[error_name]

        model_calls, store = _run(tmp_path / f"run-{number}", monkeypatch, api)

        if point[0] != "sendChatAction":
            assert api.calls[point[0]] >= point[1], point  # the failure was injected
        _assert_one_turn_delivered(api, model_calls, store)


def test_crash_after_commit_does_not_rerun_model_after_restart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class CrashingApi(FakeBotApi):
        def _handle(self, request: httpx2.Request) -> httpx2.Response:
            if request.url.path.endswith("/sendRichMessage"):
                raise SystemExit("process killed after the turn was committed")
            return super()._handle(request)

    monkeypatch.setattr("filo.telegram.time.sleep", lambda _seconds: None)
    crashing = CrashingApi(_update())
    first_calls: list[str] = []
    channel, store = _channel(tmp_path, first_calls, transport=crashing)
    with pytest.raises(SystemExit):
        channel.run()
    assert len(first_calls) == 2
    pending = store.load_app_state()
    assert pending.telegram_update_offset == 42
    assert _queued(store)[0].text == REPLY

    restarted = FakeBotApi(_update())
    model_calls, store = _run(tmp_path, monkeypatch, restarted)

    assert model_calls == []
    assert _archived_user_messages(store) == [USER_TEXT]
    assert restarted.delivered[0][1] == REPLY
    assert _queued(store) == []


def test_failed_outbox_write_rolls_back_turn_and_reports_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    api = FakeBotApi(_update())
    model_calls: list[str] = []
    channel, store = _channel(tmp_path, model_calls, transport=api)
    queue = store.queue_telegram_output
    failed = False

    def failing_queue(deliveries: list[TelegramDelivery], **kwargs: Any) -> None:
        nonlocal failed
        if deliveries and not failed:
            failed = True
            raise OSError("disk full")
        queue(deliveries, **kwargs)

    monkeypatch.setattr(store, "queue_telegram_output", failing_queue)

    assert channel.process_update(_update()) is True

    assert _archived_user_messages(store) == []
    assert store.list_claims() == []
    assert store.load_app_state().telegram_update_offset == 42
    texts = [text for _method, text in api.delivered]
    assert texts[-1] == classify(OSError("disk full")).notice()
    assert REPLY not in texts
    assert not any("THIS TURN'S RECORD" in text for text in texts)


@pytest.mark.parametrize("variant", ["photo", "stranger", "group", "bot"])
def test_rejected_updates_never_reach_the_model(tmp_path: Path, variant: str) -> None:
    api = FakeBotApi(_update())
    model_calls: list[str] = []
    channel, store = _channel(tmp_path, model_calls, transport=api)
    update = _update()
    message = update["message"]
    if variant == "photo":
        del message["text"]
        message["photo"] = [{"file_id": "opaque"}]
    elif variant == "stranger":
        message["from"]["id"] = message["chat"]["id"] = 99
    elif variant == "group":
        message["chat"]["type"] = "group"
    else:
        message["from"]["is_bot"] = True

    channel.process_update(update)

    assert model_calls == []
    assert _archived_user_messages(store) == []
    assert store.load_app_state().telegram_update_offset == 42
    assert [text for _method, text in api.delivered] == (
        [channel._unsupported_message()] if variant == "photo" else []
    )


def _crash_after_commit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> MemoryStore:
    class CrashingApi(FakeBotApi):
        def _handle(self, request: httpx2.Request) -> httpx2.Response:
            if request.url.path.endswith("/sendRichMessage"):
                raise SystemExit("process killed after the turn was committed")
            return super()._handle(request)

    monkeypatch.setattr("filo.telegram.time.sleep", lambda _seconds: None)
    channel, store = _channel(tmp_path, [], transport=CrashingApi(_update()))
    with pytest.raises(SystemExit):
        channel.run()
    assert _queued(store)
    return store


@pytest.mark.parametrize("operation", ["forget", "delete_session", "delete_before", "retention"])
def test_local_deletion_discards_undelivered_replies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, operation: str
) -> None:
    store = _crash_after_commit(tmp_path, monkeypatch)
    later = datetime.now(UTC) + timedelta(days=30)
    if operation == "forget":
        store.forget_claim(store.list_claims()[0].id)
    elif operation == "delete_session":
        assert store.delete_session(store.list_sessions()[0].id)
    elif operation == "delete_before":
        assert store.delete_before(later)["sessions"] == 1
    else:
        store.apply_retention(RetentionPolicy(raw_message_days=1), now=later)
    assert _queued(store) == []

    restarted = FakeBotApi(_update())
    model_calls, _store = _run(tmp_path, monkeypatch, restarted)

    assert model_calls == []
    assert restarted.delivered == []


def test_ephemeral_mode_keeps_queued_replies_off_disk(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = MemoryStore(tmp_path)
    state = config.load_app_state()
    state.telegram_consent_version = CONSENT_VERSION
    config.save_app_state(state)
    model_calls: list[str] = []
    conversation = MemoryStore(ephemeral=True)
    session = ChatSession(
        _counting_model(model_calls, use_tool=False),  # write tools are absent here
        ProtocolPack.load(Path("protocols/transdiagnostic")),
        conversation,
        "en-US",
        memory_mode=MemoryMode.EPHEMERAL,
    )
    disk_outboxes: list[int] = []

    class ObservingApi(FakeBotApi):
        def _handle(self, request: httpx2.Request) -> httpx2.Response:
            disk_outboxes.append(len(_queued(config)))
            return super()._handle(request)

    api = ObservingApi(_update(), polls=5)
    api.fail_at = ("sendRichMessage", 1)
    api.error = ERRORS["rate_limit"]
    channel = TelegramChannel(
        TelegramBot("synthetic-token", transport=api),
        session,
        conversation,
        42,
        configuration_store=config,
    )
    monkeypatch.setattr("filo.telegram.time.sleep", lambda _seconds: None)

    with pytest.raises(KeyboardInterrupt):
        channel.run()

    assert set(disk_outboxes) == {0}
    assert len(model_calls) == 1
    assert [text for _method, text in api.delivered].count(REPLY) == 1
    assert config.load_app_state().telegram_update_offset == 42
    assert config.export()["messages"] == []


def _ephemeral_channel(
    path: Path,
    model_calls: list[str],
    allowed_user_id: int = 42,
    *,
    transport: httpx2.BaseTransport | None = None,
) -> TelegramChannel:
    config = MemoryStore(path)
    conversation = MemoryStore(ephemeral=True)
    session = ChatSession(
        _counting_model(model_calls, use_tool=False),
        ProtocolPack.load(Path("protocols/transdiagnostic")),
        conversation,
        "en-US",
        memory_mode=MemoryMode.EPHEMERAL,
    )
    return TelegramChannel(
        TelegramBot("synthetic-token", transport=transport),
        session,
        conversation,
        allowed_user_id,
        configuration_store=config,
    )


def test_ephemeral_restart_delivers_replies_queued_by_a_durable_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _crash_after_commit(tmp_path, monkeypatch)
    restarted = FakeBotApi(_update())
    model_calls: list[str] = []
    channel = _ephemeral_channel(tmp_path, model_calls, transport=restarted)

    with pytest.raises(KeyboardInterrupt):
        channel.run()

    assert model_calls == []
    assert restarted.delivered[0][1] == REPLY
    assert _queued(MemoryStore(tmp_path)) == []


def test_queued_replies_are_never_sent_to_an_unpaired_chat(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = _crash_after_commit(tmp_path, monkeypatch)
    state = store.load_app_state()
    state.telegram_allowed_user_id = 43  # setup paired a different account
    store.save_app_state(state)
    restarted = FakeBotApi(_update())
    channel, store = _channel(tmp_path, [], transport=restarted)
    channel.allowed_user_id = 43

    with pytest.raises(KeyboardInterrupt):
        channel.run()

    assert restarted.delivered == []
    assert _queued(store) == []


def test_privacy_view_states_what_ephemeral_mode_still_saves(tmp_path: Path) -> None:
    channel = _ephemeral_channel(tmp_path, [])

    privacy = channel._privacy()

    assert "writes nothing to disk" not in privacy
    assert "ephemeral writes no conversation content to disk" in privacy
    assert "update position is still saved" in privacy


def test_typing_indicator_waits_out_flood_control(tmp_path: Path) -> None:
    class RateLimitedBot:
        def send_typing(self, chat_id: int) -> None:
            raise TelegramError("Too Many Requests", error_code=429, retry_after=30)

    class RecordingStop:
        def __init__(self) -> None:
            self.waits: list[float] = []

        def wait(self, timeout: float) -> bool:
            self.waits.append(timeout)
            return len(self.waits) == 2

    channel, _store = _channel(tmp_path, [])
    channel.bot = RateLimitedBot()  # type: ignore[assignment]
    stop = RecordingStop()

    channel._keep_typing(42, stop)  # type: ignore[arg-type]

    assert stop.waits == [30, 30]


def test_request_timeout_is_transient() -> None:
    assert not TelegramError("timeout", error_code=408).fatal
    assert not TelegramError("flood", error_code=429).fatal
    assert TelegramError("blocked", error_code=403).fatal


def test_running_listener_stops_delivering_once_setup_pairs_another_account(
    tmp_path: Path,
) -> None:
    store = MemoryStore(tmp_path)
    state = store.load_app_state()
    state.telegram_allowed_user_id = 42
    store.save_app_state(state)
    store.queue_telegram_output([TelegramDelivery(chat_id=42, text=REPLY)])
    sent: list[int] = []

    class RecordingBot:
        def send_message(self, chat_id: int, text: str) -> None:
            sent.append(chat_id)

    channel, _store = _channel(tmp_path, [])
    channel.bot = RecordingBot()  # type: ignore[assignment]
    state = store.load_app_state()
    state.telegram_allowed_user_id = 43  # setup re-paired while this listener runs
    store.save_app_state(state)

    channel.deliver_pending()

    assert sent == []
    assert _queued(store) == []


def test_unchanged_pairing_still_honors_an_explicit_listener_override(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path)
    state = store.load_app_state()
    state.telegram_allowed_user_id = 42
    store.save_app_state(state)
    store.queue_telegram_output([TelegramDelivery(chat_id=50, text=REPLY)])
    sent: list[int] = []

    class RecordingBot:
        def send_message(self, chat_id: int, text: str) -> None:
            sent.append(chat_id)

    channel, _store = _channel(tmp_path, [])
    channel.bot = RecordingBot()  # type: ignore[assignment]
    channel.allowed_user_id = 50  # filo telegram --allowed-user-id 50

    channel.deliver_pending()

    assert sent == [50]


def test_a_model_correction_in_another_conversation_keeps_the_queue_discarded(
    tmp_path: Path,
) -> None:
    store = MemoryStore(tmp_path)
    message_id = store.save_turn(store.start_session(), USER_TEXT, "Noted.", [])
    store.add_user_reports(
        [UserReport(kind=MemoryKind.PATTERN, content=USER_TEXT, evidence_quote=USER_TEXT)],
        message_id,
        USER_TEXT,
    )
    claim_id = store.list_claims()[0].id
    store.queue_telegram_output([TelegramDelivery(chat_id=42, text=f"Saved fact: {USER_TEXT}")])
    correction = "I do not work from home anymore"

    async def stream(messages: list[Any], _info: Any):
        returned = any(
            getattr(part, "part_kind", "") == "tool-return"
            for message in messages[-1:]
            for part in message.parts
        )
        if returned:
            yield "Thanks for correcting that."
            return
        yield {
            0: DeltaToolCall(
                name="correct_claim",
                json_args=json.dumps(
                    {"correction": {"memory_id": claim_id, "correction_quote": correction}}
                ),
                tool_call_id="call-1",
            )
        }

    ChatSession(
        FunctionModel(stream_function=stream),
        ProtocolPack.load(Path("protocols/transdiagnostic")),
        store,
        "en-US",
    ).respond(correction)

    assert store.list_claims() == []
    assert _queued(store) == []


def test_delivery_never_restores_a_queue_discarded_while_it_was_sending(tmp_path: Path) -> None:
    channel, store = _channel(tmp_path, [])
    store.queue_telegram_output(
        [TelegramDelivery(chat_id=42, text="first"), TelegramDelivery(chat_id=42, text="second")]
    )
    sent: list[str] = []

    class ForgettingBot:
        def send_message(self, chat_id: int, text: str) -> None:
            sent.append(text)
            store._discard_telegram_output()  # `filo memory forget` in another process

    channel.bot = ForgettingBot()  # type: ignore[assignment]

    channel.deliver_pending()

    assert sent == ["first"]
    assert _queued(store) == []


def test_retention_at_startup_keeps_replies_a_crash_left_queued(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path)
    long_ago = datetime.now(UTC) - timedelta(days=30)
    store.save_turn(store.start_session(long_ago), "an old message", "old reply", [], long_ago)
    store.queue_telegram_output([TelegramDelivery(chat_id=42, text="stale")], now=long_ago)
    store.queue_telegram_output([TelegramDelivery(chat_id=42, text=REPLY)])

    result = store.apply_retention(RetentionPolicy(raw_message_days=7))

    assert result["messages"] == 2
    assert [item.text for item in _queued(store)] == [REPLY]


def test_messages_from_an_unpaired_account_never_reach_the_model(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path)
    state = store.load_app_state()
    state.telegram_allowed_user_id = 42
    store.save_app_state(state)
    model_calls: list[str] = []
    channel, store = _channel(tmp_path, model_calls)
    state = store.load_app_state()
    state.telegram_allowed_user_id = 43  # setup re-paired while this listener runs
    store.save_app_state(state)

    assert channel.accept_update(_update()) is False

    assert model_calls == []
    assert _archived_user_messages(store) == []


def test_a_slow_typing_request_does_not_hold_back_the_reply(tmp_path: Path) -> None:
    class SlowTypingApi(FakeBotApi):
        def _handle(self, request: httpx2.Request) -> httpx2.Response:
            if request.url.path.endswith("/sendChatAction"):
                time.sleep(3)
            return super()._handle(request)

    api = SlowTypingApi(_update())
    channel, _store = _channel(tmp_path, [], transport=api)

    started = time.monotonic()
    channel.process_update(_update())

    assert time.monotonic() - started < 2.5
    assert api.delivered[-2][1] == REPLY


def test_consent_is_recorded_only_together_with_its_reply_and_offset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    channel, store = _channel(tmp_path, [])
    state = store.load_app_state()
    state.telegram_consent_version = None
    store.save_app_state(state)
    update = _update()
    update["message"]["text"] = "/consent I UNDERSTAND"

    def crash(*_args: Any, **_kwargs: Any) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(store, "queue_telegram_output", crash)
    with pytest.raises(OSError):
        channel.accept_update(update)
    assert store.load_app_state().telegram_consent_version is None
    assert store.load_app_state().telegram_update_offset is None

    monkeypatch.undo()
    channel.accept_update(update)
    state = store.load_app_state()
    assert state.telegram_consent_version == CONSENT_VERSION
    assert state.telegram_update_offset == 42
    assert len(_queued(store)) == 1


def test_a_view_rendered_before_a_local_deletion_is_never_queued(tmp_path: Path) -> None:
    channel, store = _channel(tmp_path, [])
    message_id = store.save_turn(store.start_session(), USER_TEXT, "Noted.", [])
    store.add_user_reports(
        [UserReport(kind=MemoryKind.PATTERN, content=USER_TEXT, evidence_quote=USER_TEXT)],
        message_id,
        USER_TEXT,
    )
    claim_id = store.list_claims()[0].id
    render = channel._memory
    renders: list[str] = []

    def render_then_forget(argument: str | None) -> str:
        view = render(argument)
        renders.append(view)
        if len(renders) == 1:
            store.forget_claim(claim_id)  # `filo memory forget` lands mid-render
        return view

    channel._memory = render_then_forget  # type: ignore[method-assign]
    update = _update()
    update["message"]["text"] = "/memory"

    channel.accept_update(update)

    assert USER_TEXT in renders[0]
    queued = [item.text for item in _queued(store)]
    assert len(queued) == 1
    assert USER_TEXT not in queued[0]
    assert store.load_app_state().telegram_update_offset == 42


def test_old_listener_stops_without_consuming_the_new_accounts_updates(
    tmp_path: Path,
) -> None:
    store = MemoryStore(tmp_path)
    state = store.load_app_state()
    state.telegram_allowed_user_id = 42
    store.save_app_state(state)
    model_calls: list[str] = []
    from_new_account = _update()
    from_new_account["message"]["from"]["id"] = from_new_account["message"]["chat"]["id"] = 43

    class RepairingApi(FakeBotApi):
        def _handle(self, request: httpx2.Request) -> httpx2.Response:
            if request.url.path.endswith("/getUpdates"):
                state = store.load_app_state()
                state.telegram_allowed_user_id = 43  # setup re-pairs during this poll
                store.save_app_state(state)
                store.queue_telegram_output([TelegramDelivery(chat_id=43, text="for B")])
            return super()._handle(request)

    api = RepairingApi(from_new_account)
    channel, store = _channel(tmp_path, model_calls, transport=api)

    channel.run()  # no bot token is stored, so the reload stops cleanly

    assert api.calls["getUpdates"] == 1  # no later poll confirms the update to Telegram
    assert store.load_app_state().telegram_update_offset is None
    assert model_calls == []
    assert [item.text for item in _queued(store)] == ["for B"]
    assert channel.bot._client.is_closed


def _configured(tmp_path: Path, token: str = "token-a") -> MemoryStore:
    store = MemoryStore(tmp_path)
    store.save_secret(TELEGRAM_SECRET, token.encode())
    state = store.load_app_state()
    state.telegram_allowed_user_id = 42
    store.save_app_state(state)
    return store


def test_listener_reloads_a_new_pairing_in_process_and_answers_it(
    tmp_path: Path,
) -> None:
    store = _configured(tmp_path)
    model_calls: list[str] = []
    from_new_account = _update()
    from_new_account["message"]["from"]["id"] = from_new_account["message"]["chat"]["id"] = 43
    repaired = False

    class RepairingApi(FakeBotApi):
        def _handle(self, request: httpx2.Request) -> httpx2.Response:
            nonlocal repaired
            if request.url.path.endswith("/getUpdates") and not repaired:
                repaired = True
                state = store.load_app_state()
                state.telegram_allowed_user_id = 43
                store.save_app_state(state)
            return super()._handle(request)

    api = RepairingApi(from_new_account, polls=4)
    channel, store = _channel(tmp_path, model_calls, transport=api)
    initial_bot = channel.bot

    with pytest.raises(KeyboardInterrupt):
        channel.run()

    assert initial_bot._client.is_closed
    assert channel.bot._client.is_closed
    assert channel.allowed_user_id == 43
    assert api.calls["getMe"] == 2  # the listener started again with the new pairing
    assert len(model_calls) == 2
    assert store.load_app_state().telegram_update_offset == 42
    assert REPLY in [text for _method, text in api.delivered]


def test_a_new_bot_token_for_the_same_account_reloads_the_listener(
    tmp_path: Path,
) -> None:
    store = _configured(tmp_path, "token-a")
    swapped = False

    class SwappingApi(FakeBotApi):
        def _handle(self, request: httpx2.Request) -> httpx2.Response:
            nonlocal swapped
            if request.url.path.endswith("/getUpdates") and not swapped:
                swapped = True
                store.save_secret(TELEGRAM_SECRET, b"token-b")  # setup with a new bot
                state = store.load_app_state()
                state.telegram_update_offset = 7  # the new bot's own update position
                store.save_app_state(state)
            return super()._handle(request)

    api = SwappingApi(_update(), polls=1)
    channel, store = _channel(tmp_path, [], transport=api)
    initial_bot = channel.bot

    with pytest.raises(KeyboardInterrupt):
        channel.run()

    assert initial_bot._client.is_closed
    assert channel.bot._client.is_closed
    assert channel.bot._base_url.endswith("/bottoken-b")
    assert store.load_app_state().telegram_update_offset == 7  # not pushed by the old bot
    assert "token-a" not in repr(channel._configured_as)


def test_listener_without_any_configuration_left_stops_cleanly(tmp_path: Path) -> None:
    store = _configured(tmp_path)
    channel, store = _channel(tmp_path, [])
    store.delete_all()

    with pytest.raises(_ConfigurationChanged):
        channel._check_configuration()


def test_a_listener_override_skips_rows_for_the_saved_pairing_and_delivers_its_own(
    tmp_path: Path,
) -> None:
    store = _configured(tmp_path)
    store.queue_telegram_output([TelegramDelivery(chat_id=42, text="for the paired account")])
    store.queue_telegram_output([TelegramDelivery(chat_id=50, text="for the override")])
    sent: list[tuple[int, str]] = []

    class RecordingBot:
        def send_message(self, chat_id: int, text: str) -> None:
            sent.append((chat_id, text))

    channel, store = _channel(tmp_path, [])
    channel.bot = RecordingBot()  # type: ignore[assignment]
    channel.allowed_user_id = 50  # filo telegram --allowed-user-id 50

    channel.deliver_pending()

    assert sent == [(50, "for the override")]
    assert [item.text for item in _queued(store)] == ["for the paired account"]


def test_a_reply_written_while_memory_was_deleted_is_replaced_by_a_notice(
    tmp_path: Path,
) -> None:
    store = MemoryStore(tmp_path)
    message_id = store.save_turn(store.start_session(), "I live alone", "Noted.", [])
    store.add_user_reports(
        [
            UserReport(
                kind=MemoryKind.PATTERN, content="I live alone", evidence_quote="I live alone"
            )
        ],
        message_id,
        "I live alone",
    )
    claim_id = store.list_claims()[0].id
    api = FakeBotApi(_update())
    channel, store = _channel(tmp_path, [], transport=api)

    async def stream(messages: list[Any], _info: Any):
        store.forget_claim(claim_id)  # `filo memory forget` while the reply is written
        yield "You mentioned you live alone."

    channel.session.model = FunctionModel(stream_function=stream)

    channel.process_update(_update())

    texts = [text for _method, text in api.delivered]
    assert "You mentioned you live alone." not in texts
    assert texts[-1] == channel._memory_changed()
    assert USER_TEXT in _archived_user_messages(store)  # the turn itself stays committed
    assert store.load_app_state().telegram_update_offset == 42


def test_delete_data_keeps_a_view_rendered_before_it_from_being_queued(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path)
    rendered_at = store.telegram_output_epoch()

    store.delete_all()

    queued = store.queue_telegram_output(
        [TelegramDelivery(chat_id=42, text="stale view")], rendered_at_epoch=rendered_at
    )
    assert queued is False
    assert _queued(store) == []


def test_queue_writes_wait_for_a_concurrent_writer_instead_of_failing(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path)
    store.queue_telegram_output([TelegramDelivery(chat_id=42, text="first")])
    ready = threading.Event()

    def other_process() -> None:
        other = sqlite3.connect(store.database_path, autocommit=False)
        other.execute("DELETE FROM telegram_outbox")  # holds the write lock
        ready.set()
        time.sleep(1)
        other.commit()
        other.close()

    writer = threading.Thread(target=other_process)
    writer.start()
    ready.wait()

    queued = store.queue_telegram_output(
        [TelegramDelivery(chat_id=42, text="second")],
        update_offset=10,
        rendered_at_epoch=store.telegram_output_epoch(),
    )
    writer.join()

    assert queued is True
    assert [item.text for item in _queued(store)] == ["second"]
    assert store.load_app_state().telegram_update_offset == 10


def test_listener_retries_when_the_store_stays_locked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model_calls: list[str] = []
    api = FakeBotApi(_update())
    channel, store = _channel(tmp_path, model_calls, transport=api)
    accept = channel.accept_update
    attempts: list[int] = []

    def locked_once(update: dict[str, Any]) -> bool:
        attempts.append(update["update_id"])
        if len(attempts) == 1:
            raise sqlite3.OperationalError("database is locked")
        return accept(update)

    channel.accept_update = locked_once  # type: ignore[method-assign]
    monkeypatch.setattr("filo.telegram.time.sleep", lambda _seconds: None)

    with pytest.raises(KeyboardInterrupt):
        channel.run()

    assert attempts == [41, 41]
    assert len(model_calls) == 2
    assert store.load_app_state().telegram_update_offset == 42


def test_burst_merge_commits_merged_turn_and_last_offset_atomically(
    tmp_path: Path,
) -> None:
    batches = iter(
        [
            [
                {
                    "update_id": 41,
                    "message": {
                        "from": {"id": 42},
                        "chat": {"id": 42, "type": "private"},
                        "date": 1_000,
                        "text": "I work from home",
                    },
                }
            ],
            [
                {
                    "update_id": 42,
                    "message": {
                        "from": {"id": 42},
                        "chat": {"id": 42, "type": "private"},
                        "date": 1_003,
                        "text": "and I rarely go out",
                    },
                },
                {
                    "update_id": 43,
                    "message": {
                        "from": {"id": 42},
                        "chat": {"id": 42, "type": "private"},
                        "date": 1_004,
                        "text": "/status",
                    },
                },
            ],
            [],
        ]
    )
    delivered: list[tuple[str, str]] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        method = request.url.path.rsplit("/", 1)[-1]
        payload = json.loads(request.content)
        if method == "getMe":
            return httpx2.Response(200, json={"ok": True, "result": {"username": "burst_bot"}})
        if method == "getUpdates":
            try:
                updates = next(batches)
            except StopIteration as error:
                raise KeyboardInterrupt from error
            return httpx2.Response(200, json={"ok": True, "result": updates})
        if method == "sendMessage":
            delivered.append((method, payload["text"]))
        elif method == "sendRichMessage":
            delivered.append((method, payload["rich_message"]["markdown"]))
        return httpx2.Response(200, json={"ok": True, "result": True})

    model_calls: list[str] = []
    channel, store = _channel(tmp_path, model_calls, transport=httpx2.MockTransport(handler))
    channel.session.model = _counting_model(model_calls, use_tool=False)

    with pytest.raises(KeyboardInterrupt):
        channel.run()

    assert len(model_calls) == 1
    assert _archived_user_messages(store) == ["I work from home\n\nand I rarely go out"]
    assert store.load_app_state().telegram_update_offset == 44
    assert any(method == "sendRichMessage" and text == REPLY for method, text in delivered)
    assert any(method == "sendMessage" and "STATUS" in text for method, text in delivered)


def test_permanent_delivery_drop_vs_fatal_token_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    secret_token = "999999:SUPER_SECRET_BOT_TOKEN"
    store = MemoryStore(tmp_path)
    state = store.load_app_state()
    state.telegram_allowed_user_id = 42
    state.telegram_consent_version = CONSENT_VERSION
    store.save_app_state(state)
    store.queue_telegram_output(
        [
            TelegramDelivery(chat_id=42, text="first blocked"),
            TelegramDelivery(chat_id=42, text="second delivered"),
        ]
    )
    sent: list[str] = []

    def drop_handler(request: httpx2.Request) -> httpx2.Response:
        payload = json.loads(request.content)
        if payload["text"] == "first blocked":
            return httpx2.Response(
                403,
                json={
                    "ok": False,
                    "error_code": 403,
                    "description": f"Forbidden: bot {secret_token} was blocked",
                },
            )
        sent.append(payload["text"])
        return httpx2.Response(200, json={"ok": True, "result": True})

    session = ChatSession(
        _counting_model([], use_tool=False),
        ProtocolPack.load(Path("protocols/transdiagnostic")),
        store,
        "en-US",
    )
    channel = TelegramChannel(
        TelegramBot(secret_token, transport=httpx2.MockTransport(drop_handler)),
        session,
        store,
        42,
    )
    channel.deliver_pending()
    channel.bot.close()

    assert sent == ["second delivered"]
    assert _queued(store) == []
    log = capsys.readouterr().out
    assert secret_token not in log

    def revoked_handler(_request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(
            401,
            json={
                "ok": False,
                "error_code": 401,
                "description": f"Unauthorized {secret_token}",
            },
        )

    revoked_channel = TelegramChannel(
        TelegramBot(secret_token, transport=httpx2.MockTransport(revoked_handler)),
        session,
        store,
        42,
    )
    with pytest.raises(TelegramError) as raised:
        revoked_channel.run()
    assert raised.value.fatal is True
    assert raised.value.error_code == 401
    assert secret_token not in str(raised.value)
    assert revoked_channel.bot._client.is_closed


def test_burst_debounce_never_loses_messages_on_locked_db(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Simulated Telegram server confirms updates < offset; locked DB retry loses nothing."""
    now = [0.0]

    def fake_monotonic() -> float:
        return now[0]

    def fake_sleep(seconds: float) -> None:
        now[0] += max(0.0, seconds)

    monkeypatch.setattr("filo.telegram.time.monotonic", fake_monotonic)
    monkeypatch.setattr("filo.telegram.time.sleep", fake_sleep)

    first = {
        "update_id": 41,
        "message": {
            "from": {"id": 42},
            "chat": {"id": 42, "type": "private"},
            "date": 1_000,
            "text": "Part one of burst",
        },
    }
    second = {
        "update_id": 42,
        "message": {
            "from": {"id": 42},
            "chat": {"id": 42, "type": "private"},
            "date": 1_002,
            "text": "Part two of burst",
        },
    }

    class ConfirmingTelegramApi(httpx2.MockTransport):
        def __init__(self) -> None:
            super().__init__(self._handle)
            self.queue: list[tuple[float, dict[str, Any]]] = [(0.0, first), (0.2, second)]
            self.confirmed_below = 0
            self.get_updates_offsets: list[tuple[int | None, int]] = []
            self.delivered: list[str] = []
            self.empty_long_polls = 0

        def _handle(self, request: httpx2.Request) -> httpx2.Response:
            method = request.url.path.rsplit("/", 1)[-1]
            payload = json.loads(request.content)
            result: Any = True
            if method == "getMe":
                result = {"username": "burst_bot"}
            elif method == "getUpdates":
                offset = payload.get("offset")
                timeout = payload.get("timeout", 30)
                self.get_updates_offsets.append((offset, timeout))
                if isinstance(offset, int):
                    self.confirmed_below = max(self.confirmed_below, offset)
                self.queue = [
                    (when, upd)
                    for when, upd in self.queue
                    if upd["update_id"] >= self.confirmed_below
                ]
                ready = [upd for when, upd in self.queue if when <= now[0]]
                if timeout > 0 and not ready:
                    self.empty_long_polls += 1
                    if self.empty_long_polls >= 1:
                        raise KeyboardInterrupt
                result = ready
            elif method == "sendRichMessage":
                self.delivered.append(payload["rich_message"]["markdown"])
            elif method == "sendMessage":
                self.delivered.append(payload["text"])
            return httpx2.Response(200, json={"ok": True, "result": result})

    api = ConfirmingTelegramApi()
    model_calls: list[str] = []
    channel, store = _channel(tmp_path, model_calls, transport=api)
    channel.burst_debounce_seconds = 0.5

    real_accept = channel.accept_update
    locked_once = False

    def locked_first_accept(update: dict[str, Any]) -> bool:
        nonlocal locked_once
        if not locked_once:
            locked_once = True
            raise sqlite3.OperationalError("database is locked")
        return real_accept(update)

    monkeypatch.setattr(channel, "accept_update", locked_first_accept)

    with pytest.raises(KeyboardInterrupt):
        channel.run()

    assert locked_once is True
    # No debounce poll ever passed offset > 41 before commit.
    debounce_calls = [item for item in api.get_updates_offsets if item[1] == 0]
    assert debounce_calls and all(offset == 41 for offset, _ in debounce_calls)
    assert _archived_user_messages(store) == ["Part one of burst\n\nPart two of burst"]
    assert store.load_app_state().telegram_update_offset == 43
    assert REPLY in api.delivered
