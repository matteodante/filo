import asyncio
from pathlib import Path
from typing import Any

from pydantic_ai import CancellationToken, models
from pydantic_ai.exceptions import RunCancelled
from pydantic_ai.models.function import FunctionModel
from textual.command import CommandPalette
from textual.containers import VerticalScroll
from textual.widgets import Collapsible, Markdown, Static

from filo.chat import ChatSession, ChatTurn, TurnStreamEvent, TurnStreamKind
from filo.memory import MemoryStore
from filo.protocol import ProtocolPack
from filo.tui import SLASH_COMMANDS, ChatInput, FiloApp, FiloCommandProvider

models.ALLOW_MODEL_REQUESTS = False
PACK = ProtocolPack.load(Path("protocols/transdiagnostic"))


class FakeSession:
    context_window_tokens = 128_000
    failed_text: str | None = None

    def respond(self, text: str, *, on_event: Any) -> ChatTurn:
        on_event(
            TurnStreamEvent(
                TurnStreamKind.TOOL_INPUT,
                'TOOL INPUT · retrieve_case_context\n{"query": "sleep"}',
            )
        )
        on_event(
            TurnStreamEvent(
                TurnStreamKind.TOOL_OUTPUT,
                'TOOL OUTPUT · retrieve_case_context · success\n{"claims": 1}',
            )
        )
        on_event(TurnStreamEvent(TurnStreamKind.REPLY, "**Streaming"))
        on_event(TurnStreamEvent(TurnStreamKind.REPLY, "**Streaming reply.**"))
        return ChatTurn(
            "**Streaming reply.**",
            notice="Context notice.",
            input_tokens=1_000,
            output_tokens=250,
            cache_read_tokens=500,
            cost_usd=0.0042,
        )


async def _wait_until_ready(app: FiloApp, pilot: Any, *, steps: int = 80) -> None:
    for _ in range(steps):
        await pilot.pause(0.01)
        if not app.query_one("#input", ChatInput).disabled:
            return
    raise AssertionError("Timed out waiting for TUI turn to complete.")


def test_tui_loads_history_streams_markdown_collapsible_tools_and_usage(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path)
    session = store.start_session()
    store.save_turn(session, "Earlier user message.", "**Earlier reply.**", [])
    app = FiloApp(FakeSession(), store, lambda *_: False, lambda _error: "failed")  # type: ignore[arg-type]

    async def scenario() -> None:
        async with app.run_test() as pilot:
            assert app.title == "Filo"
            assert len(app.query(".user")) == 1
            assert len(app.query(".assistant")) == 1

            await pilot.click("#input")
            await pilot.press(*"New message.", "enter")
            await _wait_until_ready(app, pilot)

            assert len(app.query(".user")) == 2
            tools = list(app.query(Collapsible))
            assert len(tools) == 2
            assert len(app.query(".tool")) == 2
            assert all(tool.collapsed for tool in tools)
            assert tools[0].title == "Tool: retrieve_case_context"
            assert tools[1].title == "Tool: retrieve_case_context · success"

            # Expanding reveals full JSON body inside the collapsible.
            tools[0].collapsed = False
            await pilot.pause()
            assert not tools[0].collapsed
            body = tools[0].query_one(".tool-body", Static).content
            assert '{"query": "sleep"}' in str(body)

            reply = app.query(".assistant").last(Markdown).source
            assert reply.startswith("**Filo**")
            assert reply.endswith("**Streaming reply.**")
            assert app.query(".notice").last(Static).content == "Context notice."
            assert not app.query_one("#input", ChatInput).disabled

            status = str(app.query_one("#status", Static).content)
            assert "1250 tok" in status
            assert "cache 50%" in status
            assert "$0.0042" in status
            assert "New message." not in status

    asyncio.run(scenario())


def test_tui_opens_at_latest_history(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path)
    session = store.start_session()
    for index in range(20):
        store.save_turn(
            session,
            f"Earlier user message {index} with enough text to fill the viewport.",
            f"Earlier assistant reply {index} with enough text to fill the viewport.",
            [],
        )
    app = FiloApp(FakeSession(), store, lambda *_: False, lambda _error: "failed")  # type: ignore[arg-type]

    async def scenario() -> None:
        async with app.run_test(size=(80, 24)) as pilot:
            await pilot.pause()
            conversation = app.query_one("#conversation", VerticalScroll)
            assert conversation.max_scroll_y > 0
            assert conversation.is_vertical_scroll_end

    asyncio.run(scenario())


def test_tui_stream_handles_empty_and_non_prefix_rejected_attempt_resets(tmp_path: Path) -> None:
    class RetryStreamSession:
        context_window_tokens = 128_000
        failed_text: str | None = None

        async def respond_async(
            self,
            text: str,
            *,
            on_stream: Any = None,
            cancellation_token: CancellationToken | None = None,
        ) -> ChatTurn:
            assert on_stream is not None
            # Attempt 1 streams, then gets rejected via empty reset.
            on_stream(TurnStreamEvent(TurnStreamKind.REPLY, "Bad first draft"))
            await asyncio.sleep(0.01)
            on_stream(TurnStreamEvent(TurnStreamKind.REPLY, ""))
            await asyncio.sleep(0.01)
            # Attempt 2 streams, then gets replaced directly by a non-prefix attempt 3.
            on_stream(TurnStreamEvent(TurnStreamKind.REPLY, "Wrong second attempt"))
            await asyncio.sleep(0.01)
            on_stream(TurnStreamEvent(TurnStreamKind.REPLY, "Final "))
            await asyncio.sleep(0.01)
            on_stream(TurnStreamEvent(TurnStreamKind.REPLY, "Final validated answer."))
            return ChatTurn("Final validated answer.")

    store = MemoryStore(tmp_path)
    app = FiloApp(RetryStreamSession(), store, lambda *_: False, lambda _error: "failed")  # type: ignore[arg-type]

    async def scenario() -> None:
        async with app.run_test() as pilot:
            await pilot.click("#input")
            await pilot.press(*"Test retry", "enter")
            await _wait_until_ready(app, pilot)

            reply = app.query(".assistant").last(Markdown).source
            assert "Bad first draft" not in reply
            assert "Wrong second attempt" not in reply
            assert reply == "**Filo**\n\nFinal validated answer."

    asyncio.run(scenario())


def test_tui_preserves_user_scroll_up_during_streaming(tmp_path: Path) -> None:
    gate = asyncio.Event()
    started = asyncio.Event()

    class SlowStreamSession:
        context_window_tokens = 128_000
        failed_text: str | None = None

        async def respond_async(
            self,
            text: str,
            *,
            on_stream: Any = None,
            cancellation_token: CancellationToken | None = None,
        ) -> ChatTurn:
            assert on_stream is not None
            on_stream(TurnStreamEvent(TurnStreamKind.REPLY, "Chunk one.\n\n"))
            started.set()
            await gate.wait()
            accumulated = "Chunk one.\n\n"
            for index in range(12):
                accumulated += f"Streamed paragraph {index} with several words.\n\n"
                on_stream(TurnStreamEvent(TurnStreamKind.REPLY, accumulated))
                await asyncio.sleep(0.005)
            return ChatTurn(accumulated.strip())

    store = MemoryStore(tmp_path)
    session = store.start_session()
    for index in range(15):
        store.save_turn(
            session,
            f"History user {index} filling the scrollback buffer.",
            f"History assistant {index} filling the scrollback buffer.",
            [],
        )
    app = FiloApp(SlowStreamSession(), store, lambda *_: False, lambda _error: "failed")  # type: ignore[arg-type]

    async def scenario() -> None:
        async with app.run_test(size=(80, 24)) as pilot:
            await pilot.pause()
            conversation = app.query_one("#conversation", VerticalScroll)
            await pilot.click("#input")
            await pilot.press(*"Stream while scrolled", "enter")
            await asyncio.wait_for(started.wait(), timeout=2.0)
            await pilot.pause(0.02)

            # Scroll away from the bottom before the remaining chunks arrive.
            conversation.scroll_to(y=4, animate=False)
            await pilot.pause(0.02)
            pinned_y = conversation.scroll_y
            assert not conversation.is_vertical_scroll_end

            gate.set()
            await _wait_until_ready(app, pilot)
            await pilot.pause(0.05)

            assert conversation.scroll_y == pinned_y
            assert not conversation.is_vertical_scroll_end

    asyncio.run(scenario())


def test_tui_multiline_input_newline_submit_history_and_tab_completion(tmp_path: Path) -> None:
    received: list[str] = []

    class EchoSession:
        context_window_tokens = 128_000
        failed_text: str | None = None

        async def respond_async(
            self,
            text: str,
            *,
            on_stream: Any = None,
            cancellation_token: CancellationToken | None = None,
        ) -> ChatTurn:
            received.append(text)
            return ChatTurn(f"Echo: {text}")

    store = MemoryStore(tmp_path)
    app = FiloApp(EchoSession(), store, lambda *_: True, lambda _error: "failed")  # type: ignore[arg-type]

    async def scenario() -> None:
        async with app.run_test(size=(80, 24)) as pilot:
            composer = app.query_one("#input", ChatInput)
            await pilot.click("#input")
            initial_height = composer.styles.height

            # Shift+Enter and Ctrl+J insert newlines and grow height up to 6 lines (+2 border).
            await pilot.press(*"Line 1", "shift+enter", *"Line 2", "ctrl+j", *"Line 3")
            await pilot.pause()
            assert composer.text == "Line 1\nLine 2\nLine 3"
            assert composer.styles.height != initial_height
            assert composer.styles.height is not None
            assert composer.styles.height.value == 5  # 3 lines + 2 borders

            # Add more lines to verify the 6-line cap (8 total height).
            for line_num in range(4, 10):
                await pilot.press("ctrl+j", *f"Line {line_num}")
            await pilot.pause()
            assert composer.styles.height.value == 8

            # Enter submits the multiline message and resets height.
            await pilot.press("enter")
            await _wait_until_ready(app, pilot)
            assert len(received) == 1
            assert received[0].startswith("Line 1\nLine 2\nLine 3")
            assert composer.text == ""
            assert composer.styles.height.value == 3

            # Submit a second prompt to test Up/Down history and draft preservation.
            await pilot.press(*"Second prompt", "enter")
            await _wait_until_ready(app, pilot)

            await pilot.press(*"unsent draft")
            await pilot.press("up")
            assert composer.text == "Second prompt"
            await pilot.press("up")
            assert composer.text.startswith("Line 1\nLine 2")
            await pilot.press("down")
            assert composer.text == "Second prompt"
            await pilot.press("down")
            assert composer.text == "unsent draft"

            # Slash-command Tab completion.
            composer.clear_input()
            await pilot.press(*"/ca", "tab")
            assert composer.text == "/case"

            composer.clear_input()
            await pilot.press(*"/c", "tab")
            first_match = composer.text
            assert first_match in {"/case", "/crisis"}
            await pilot.press("tab")
            assert composer.text in {"/case", "/crisis"}
            assert composer.text != first_match

    asyncio.run(scenario())


def test_tui_escape_cancels_in_flight_turn_with_zero_store_writes(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path)
    started = asyncio.Event()
    observed_token: list[CancellationToken] = []

    async def slow_stream(_messages: list[Any], _info: Any):
        yield "Partial uncommitted "
        started.set()
        for _ in range(200):
            if observed_token and observed_token[0].cancelled:
                raise RunCancelled("cancelled by test")
            await asyncio.sleep(0.01)
        yield "never reached."

    chat_session = ChatSession(FunctionModel(stream_function=slow_stream), PACK, store, "en-US")
    original_respond_async = chat_session.respond_async

    async def tracked_respond_async(text: str, **kwargs: Any) -> ChatTurn:
        token = kwargs.get("cancellation_token")
        if isinstance(token, CancellationToken):
            observed_token.append(token)
        return await original_respond_async(text, **kwargs)

    chat_session.respond_async = tracked_respond_async  # type: ignore[method-assign]
    failures: list[Exception] = []
    app = FiloApp(
        chat_session,
        store,
        lambda *_: False,
        lambda error: failures.append(error) or "failed",
    )

    async def scenario() -> None:
        async with app.run_test() as pilot:
            await pilot.click("#input")
            await pilot.press(*"Please think slowly", "enter")
            await asyncio.wait_for(started.wait(), timeout=2.0)
            await pilot.pause(0.02)

            # Status shows live running state with Esc hint.
            running_status = str(app.query_one("#status", Static).content)
            assert "Thinking" in running_status

            await pilot.press("escape")
            await _wait_until_ready(app, pilot)

            assert observed_token and observed_token[0].cancelled
            assert failures == []
            assert len(app.query(".assistant")) == 0
            assert app.query(".notice").last(Static).content == "Response cancelled."
            assert not app.query_one("#input", ChatInput).disabled
            # Zero partial turn writes committed to the encrypted store.
            active = store.active_session()
            if active is not None:
                assert store.session_messages(active.id) == []

    asyncio.run(scenario())


def test_tui_drains_deferred_background_consolidation_without_blocking(tmp_path: Path) -> None:
    consolidated: list[str] = []
    done_event = asyncio.Event()

    class DeferredSession:
        context_window_tokens = 128_000
        failed_text: str | None = None

        def __init__(self) -> None:
            self._pending = ["sess-old-1"]

        @property
        def pending_consolidation_ids(self) -> tuple[str, ...]:
            return tuple(self._pending)

        def consolidate_session_by_id(self, session_id: str) -> None:
            if session_id in self._pending:
                self._pending.remove(session_id)
            consolidated.append(session_id)
            done_event.set()

        async def respond_async(
            self,
            text: str,
            *,
            on_stream: Any = None,
            cancellation_token: CancellationToken | None = None,
        ) -> ChatTurn:
            return ChatTurn("Replied cleanly.")

    store = MemoryStore(tmp_path)
    app = FiloApp(DeferredSession(), store, lambda *_: False, lambda _error: "failed")  # type: ignore[arg-type]

    async def scenario() -> None:
        async with app.run_test() as pilot:
            await pilot.click("#input")
            await pilot.press(*"Hello", "enter")
            await _wait_until_ready(app, pilot)
            await asyncio.wait_for(done_event.wait(), timeout=2.0)
            assert consolidated == ["sess-old-1"]

    asyncio.run(scenario())


def test_tui_ctrl_y_copies_latest_assistant_reply(tmp_path: Path) -> None:
    copied: list[str] = []
    store = MemoryStore(tmp_path)
    app = FiloApp(FakeSession(), store, lambda *_: False, lambda _error: "failed")  # type: ignore[arg-type]
    app.copy_to_clipboard = copied.append  # type: ignore[method-assign]

    async def scenario() -> None:
        async with app.run_test() as pilot:
            await pilot.press("ctrl+y")
            assert copied == []

            await pilot.click("#input")
            await pilot.press(*"Copy test", "enter")
            await _wait_until_ready(app, pilot)

            await pilot.press("ctrl+y")
            assert copied == ["**Streaming reply.**"]

    asyncio.run(scenario())


def test_tui_command_palette_exposes_and_runs_all_slash_commands(tmp_path: Path) -> None:
    handled: list[str] = []

    def handler(command: str, output: Any) -> bool:
        handled.append(command)
        output(f"Ran {command}")
        return True

    store = MemoryStore(tmp_path)
    app = FiloApp(FakeSession(), store, handler, lambda _error: "failed")  # type: ignore[arg-type]

    async def scenario() -> None:
        async with app.run_test() as pilot:
            provider = FiloCommandProvider(app.screen)
            discovered = [hit async for hit in provider.discover()]
            assert len(discovered) == len(SLASH_COMMANDS)
            assert {str(hit.display) for hit in discovered} == {cmd for cmd, _ in SLASH_COMMANDS}

            matches = [hit async for hit in provider.search("interventions")]
            assert any(hit.text == "/interventions" for hit in matches)

            # Open palette with Ctrl+P and verify CommandPalette mounts.
            await pilot.press("ctrl+p")
            await pilot.pause()
            assert isinstance(app.screen, CommandPalette)
            await pilot.press("escape")
            await pilot.pause()

            # Executing a palette command runs it cleanly.
            case_hit = next(hit for hit in discovered if str(hit.display) == "/case")
            result = case_hit.command()
            if asyncio.iscoroutine(result):
                await result
            await _wait_until_ready(app, pilot)
            assert handled == ["/case"]
            assert app.query(".notice").last(Static).content == "Ran /case"

    asyncio.run(scenario())


def test_tui_renders_cleanly_on_narrow_60x24_terminal_without_clipping(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path)
    app = FiloApp(FakeSession(), store, lambda *_: False, lambda _error: "failed")  # type: ignore[arg-type]

    async def scenario() -> None:
        async with app.run_test(size=(60, 24)) as pilot:
            await pilot.click("#input")
            await pilot.press(*"Narrow terminal check message.", "enter")
            await _wait_until_ready(app, pilot)
            await pilot.pause()

            width = app.size.width
            assert width == 60
            for selector in ("#conversation", "#status", "#input", ".user", ".assistant", ".tool"):
                for widget in app.query(selector):
                    assert widget.region.right <= width, f"{selector} clipped: {widget.region}"
                    assert widget.region.width > 0

    asyncio.run(scenario())
