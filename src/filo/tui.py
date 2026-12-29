"""Full-screen terminal chat built on Textual 8.2.8."""

from __future__ import annotations

import asyncio
import inspect
import threading
import time
from collections.abc import Callable
from contextlib import suppress
from functools import partial
from typing import Any, ClassVar, Literal, cast

from pydantic_ai import CancellationToken
from pydantic_ai.exceptions import RunCancelled
from textual import events, on, work
from textual.app import App, ComposeResult
from textual.binding import Binding, BindingType
from textual.command import DiscoveryHit, Hit, Hits, Provider
from textual.containers import VerticalScroll
from textual.message import Message
from textual.timer import Timer
from textual.widgets import Collapsible, Footer, Header, Markdown, Static, TextArea
from textual.widgets._markdown import MarkdownStream

from filo.chat import ChatSession, ChatTurn, TurnStreamEvent, TurnStreamKind
from filo.memory import MemoryMode, MemoryStore
from filo.wellbeing import wellbeing_offer

CommandHandler = Callable[[str, Callable[[str], None]], bool]

MAX_INPUT_LINES = 6
SLASH_COMMANDS: tuple[tuple[str, str], ...] = (
    ("/case", "Show the shared case formulation"),
    ("/memory", "Show active structured memory"),
    ("/sessions", "Show sessions and summaries"),
    ("/interventions", "Show recorded interventions and outcomes"),
    ("/recap", "Summarize recent weeks from stored records"),
    ("/wellbeing", "Start or inspect the optional WHO-5 wellbeing check"),
    ("/retry", "Send the last failed message again"),
    ("/crisis", "Show emergency resources without calling a model"),
    ("/end", "Close and summarize the current session"),
    ("/help", "List available slash commands"),
    ("/quit", "Exit Filo"),
)


def _common_prefix(values: list[str]) -> str:
    if not values:
        return ""
    shortest = min(values, key=len)
    for index, char in enumerate(shortest):
        if any(item[index] != char for item in values):
            return shortest[:index]
    return shortest


def _parse_tool_event(event: TurnStreamEvent) -> tuple[str, str]:
    """Extract ``(tool_name, collapsible_title)`` from a tool stream event."""
    header, _, _body = event.text.partition("\n")
    parts = [segment.strip() for segment in header.split("·")]
    name = parts[1] if len(parts) >= 2 and parts[1] else "tool"
    if event.kind is TurnStreamKind.TOOL_OUTPUT and len(parts) >= 3 and parts[2]:
        return name, f"Tool: {name} · {parts[2]}"
    return name, f"Tool: {name}"


class ChatInput(TextArea):
    """Auto-growing multiline composer with Enter submit, history, and slash Tab completion."""

    class Submitted(Message):
        def __init__(self, input_widget: ChatInput, value: str) -> None:
            super().__init__()
            self.input = input_widget
            self.value = value

    def __init__(
        self,
        *,
        placeholder: str = "Write a message or /help (Enter to send, Shift+Enter for newline)",
        id: str | None = None,
    ) -> None:
        super().__init__(
            "",
            soft_wrap=True,
            show_line_numbers=False,
            tab_behavior="focus",
            highlight_cursor_line=False,
            placeholder=placeholder,
            id=id,
        )
        self._history: list[str] = []
        self._history_index: int | None = None
        self._draft_text: str = ""
        self._browsing_history: bool = False
        self._completion_matches: list[str] = []
        self._completion_index: int = 0

    @property
    def value(self) -> str:
        return self.text

    def on_mount(self) -> None:
        self._sync_height()

    def on_resize(self) -> None:
        self._sync_height()

    @on(TextArea.Changed)
    def _on_text_changed(self) -> None:
        self._sync_height()

    def record_history(self, text: str) -> None:
        cleaned = text.strip()
        if cleaned and (not self._history or self._history[-1] != cleaned):
            self._history.append(cleaned)
        self._history_index = None
        self._draft_text = ""
        self._browsing_history = False
        self._completion_matches = []
        self._completion_index = 0

    def clear_input(self) -> None:
        self.clear()
        self._history_index = None
        self._draft_text = ""
        self._browsing_history = False
        self._completion_matches = []
        self._completion_index = 0
        self._sync_height()

    def _sync_height(self) -> None:
        try:
            wrapped = self.wrapped_document.height
        except Exception:
            wrapped = self.document.line_count
        lines = max(1, min(MAX_INPUT_LINES, max(self.document.line_count, wrapped)))
        self.styles.height = lines + 2

    def _load_history_entry(self, text: str, *, cursor_at_end: bool) -> None:
        self.load_text(text)
        lines = text.splitlines() or [""]
        if cursor_at_end:
            self.move_cursor((len(lines) - 1, len(lines[-1])))
        else:
            self.move_cursor((0, len(lines[0])))
        self._sync_height()

    def _complete_slash_command(self) -> bool:
        current = self.text
        if not current.startswith("/") or "\n" in current or " " in current:
            return False
        if self._completion_matches and current.lower() in self._completion_matches:
            self._completion_index = (self._completion_index + 1) % len(self._completion_matches)
            target = self._completion_matches[self._completion_index]
        else:
            matches = [
                command for command, _ in SLASH_COMMANDS if command.startswith(current.lower())
            ]
            if not matches:
                return False
            if len(matches) == 1:
                self._completion_matches = []
                self._completion_index = 0
                target = matches[0]
            else:
                prefix = _common_prefix(matches)
                self._completion_matches = matches
                if len(prefix) > len(current):
                    self._completion_index = -1
                    target = prefix
                else:
                    self._completion_index = 0
                    target = matches[0]
        self.load_text(target)
        self.move_cursor((0, len(target)))
        self._sync_height()
        return True

    async def _on_key(self, event: events.Key) -> None:
        if self.disabled or self.read_only:
            return
        key = event.key
        if key != "tab":
            self._completion_matches = []
            self._completion_index = 0
        if key == "enter":
            event.stop()
            event.prevent_default()
            self.post_message(self.Submitted(self, self.text))
            return
        if key in {"shift+enter", "ctrl+j"}:
            event.stop()
            event.prevent_default()
            start, end = self.selection
            self._replace_via_keyboard("\n", start, end)
            self._sync_height()
            return
        if key == "tab" and self._complete_slash_command():
            event.stop()
            event.prevent_default()
            return
        if key == "up" and (self.cursor_at_first_line or self._browsing_history) and self._history:
            event.stop()
            event.prevent_default()
            if self._history_index is None:
                self._draft_text = self.text
                self._history_index = len(self._history) - 1
            elif self._history_index > 0:
                self._history_index -= 1
            self._browsing_history = True
            self._load_history_entry(self._history[self._history_index], cursor_at_end=False)
            return
        if (
            key == "down"
            and (self.cursor_at_last_line or self._browsing_history)
            and self._history_index is not None
        ):
            event.stop()
            event.prevent_default()
            if self._history_index < len(self._history) - 1:
                self._history_index += 1
                self._browsing_history = True
                self._load_history_entry(self._history[self._history_index], cursor_at_end=True)
            else:
                self._history_index = None
                self._browsing_history = False
                self._load_history_entry(self._draft_text, cursor_at_end=True)
            return
        self._browsing_history = False
        if event.is_printable or key in {"backspace", "delete"}:
            self._history_index = None
        await super()._on_key(event)


class FiloCommandProvider(Provider):
    """CommandPalette provider exposing all Filo slash commands."""

    async def discover(self) -> Hits:
        app = self.app
        if not isinstance(app, FiloApp):
            return
        for command, description in SLASH_COMMANDS:
            yield DiscoveryHit(
                command,
                partial(app.run_slash_command, command),
                help=description,
            )

    async def search(self, query: str) -> Hits:
        app = self.app
        if not isinstance(app, FiloApp):
            return
        matcher = self.matcher(query)
        for command, description in SLASH_COMMANDS:
            score = max(matcher.match(command), matcher.match(f"{command} {description}"))
            if score > 0:
                yield Hit(
                    score,
                    matcher.highlight(command),
                    partial(app.run_slash_command, command),
                    text=command,
                    help=description,
                )


class FiloApp(App[None]):
    TITLE = "Filo"
    SUB_TITLE = "Experimental AI conversation"
    COMMANDS = App.COMMANDS | {FiloCommandProvider}
    CSS = """
    Screen {
        background: $surface;
    }

    #conversation {
        height: 1fr;
        padding: 1 1;
        scrollbar-size: 1 1;
    }

    .message {
        width: 1fr;
        max-width: 96;
        height: auto;
        margin: 0 2 1 2;
        padding: 0 1;
        border: round $primary;
    }

    .user {
        margin: 0 1 1 4;
        border: round $accent;
        background: $boost;
    }

    .assistant {
        margin: 0 4 1 1;
        border: round $primary;
        background: $panel;
    }

    .tool {
        width: 1fr;
        max-width: 96;
        height: auto;
        margin: 0 2 1 2;
        padding: 0 1;
        border: round $warning;
        background: $panel;
    }

    .tool-body {
        width: 1fr;
        height: auto;
        color: $text-muted;
    }

    .notice {
        width: 1fr;
        max-width: 96;
        margin: 0 2 1 2;
        color: $warning;
        border: round $warning;
    }

    .error {
        width: 1fr;
        max-width: 96;
        margin: 0 2 1 2;
        color: $error;
        border: round $error;
    }

    #status {
        height: 1;
        width: 1fr;
        padding: 0 2;
        color: $text-muted;
    }

    #input {
        width: 1fr;
        max-width: 96;
        margin: 0 2 1 2;
        min-height: 3;
        max-height: 8;
        border: round $primary;
    }
    """
    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("ctrl+q", "safe_quit", "Quit"),
        Binding("escape", "cancel_turn", "Cancel"),
        Binding("ctrl+y", "copy_last_reply", "Copy reply", priority=True),
        Binding("pageup", "page_up", "Scroll up", show=False, priority=True),
        Binding("pagedown", "page_down", "Scroll down", show=False, priority=True),
    ]

    class Streamed(Message):
        def __init__(self, event: TurnStreamEvent) -> None:
            super().__init__()
            self.event = event

    class Finished(Message):
        def __init__(
            self,
            turn: ChatTurn | None = None,
            error: Exception | None = None,
            notice: str = "",
            *,
            cancelled: bool = False,
        ) -> None:
            super().__init__()
            self.turn = turn
            self.error = error
            self.notice = notice
            self.cancelled = cancelled

    class CommandOutput(Message):
        def __init__(self, text: str) -> None:
            super().__init__()
            self.text = text

    def __init__(
        self,
        session: ChatSession,
        store: MemoryStore,
        command_handler: CommandHandler,
        report_failure: Callable[[Exception], str],
        *,
        settings_store: MemoryStore | None = None,
    ) -> None:
        super().__init__()
        self.session = session
        self.store = store
        self._settings_store = settings_store or store
        self.command_handler = command_handler
        self.report_failure = report_failure
        self._reply: Markdown | None = None
        self._reply_stream: MarkdownStream | None = None
        self._streamed_reply_text: str = ""
        self._last_assistant_reply: str | None = None
        self._busy = False
        self._running_kind: Literal["turn", "end", "command"] | None = None
        self._cancellation_token: CancellationToken | None = None
        self._turn_started_at: float | None = None
        self._active_tool_name: str | None = None
        self._status_timer: Timer | None = None
        self._consolidation_tasks: set[asyncio.Task[None]] = set()
        self._consolidation_in_flight: set[str] = set()
        self._consolidation_tokens: dict[str, CancellationToken] = {}

    def _conversation_store(self) -> MemoryStore:
        memory = getattr(self.session, "memory", None)
        return memory if memory is not None else self.store

    @staticmethod
    def _is_end_command(text: str) -> bool:
        parts = text.split(maxsplit=1)
        return bool(parts) and parts[0] == "/end"

    def compose(self) -> ComposeResult:
        yield Header()
        yield VerticalScroll(id="conversation")
        yield Static("Ready", id="status", markup=False)
        yield ChatInput(id="input")
        yield Footer()

    async def on_mount(self) -> None:
        conversation = self.query_one("#conversation", VerticalScroll)
        conversation.anchor()
        active_store = self._conversation_store()
        active = active_store.active_session()
        if active is not None:
            history = active_store.session_messages(active.id, turn_limit=50)
            widgets = [
                Markdown(
                    f"**Filo**\n\n{content}",
                    classes="message assistant",
                    open_links=True,
                )
                if role == "assistant"
                else Static(f"You\n\n{content}", classes="message user", markup=False)
                for role, content in history
            ]
            for role, content in reversed(history):
                if role == "assistant":
                    self._last_assistant_reply = content
                    break
            if widgets:
                await conversation.mount_all(widgets)
                self._scroll_end()
        self.query_one("#status", Static).update(self._context_status())
        self.query_one("#input", ChatInput).focus()

    async def on_unmount(self) -> None:
        self._stop_status_timer()
        if self._cancellation_token is not None:
            self._cancellation_token.cancel()
        await self._stop_reply_stream()
        for token in list(self._consolidation_tokens.values()):
            token.cancel()
        tasks = list(self._consolidation_tasks)
        for task in tasks:
            task.cancel()
        if tasks:
            with suppress(asyncio.CancelledError):
                await asyncio.gather(*tasks, return_exceptions=True)

    @on(ChatInput.Submitted)
    async def submit(self, message: ChatInput.Submitted) -> None:
        text = message.value.strip()
        if not text or self._busy:
            return
        message.input.record_history(text)
        message.input.clear_input()
        await self._begin_submission(text)

    async def run_slash_command(self, command: str) -> None:
        """Execute a slash command selected from the command palette."""
        if self._busy:
            self.notify("Wait for the current response to finish.", severity="warning")
            return
        await self._begin_submission(command)

    async def _begin_submission(self, text: str) -> None:
        if text == "/quit":
            self.action_safe_quit()
            return
        if text == "/retry":
            if self.session.failed_text is None:
                await self._mount_static("Nothing to retry.", "message notice", scroll=True)
                return
            text = self.session.failed_text
        await self._mount_message("user", text, scroll=True)
        is_slash = text.startswith("/")
        is_async_end = self._is_end_command(text) and callable(
            getattr(self.session, "end_async", None)
        )
        self._busy = True
        if not is_slash:
            self._running_kind = "turn"
            self._cancellation_token = CancellationToken()
        elif is_async_end:
            self._running_kind = "end"
            self._cancellation_token = CancellationToken()
        else:
            self._running_kind = "command"
            self._cancellation_token = None
        self._turn_started_at = time.monotonic()
        self._active_tool_name = None
        self._reply = None
        self._streamed_reply_text = ""
        input_widget = self.query_one("#input", ChatInput)
        input_widget.disabled = True
        self._refresh_running_status()
        self._start_status_timer()
        self.process_submission(text, self._cancellation_token)

    @work(exclusive=True, exit_on_error=False)
    async def process_submission(self, text: str, token: CancellationToken | None) -> None:
        try:
            if self._is_end_command(text) and callable(getattr(self.session, "end_async", None)):
                assert token is not None
                await self._run_end_command(token)
                self.post_message(self.Finished())
                return
            if text.startswith("/"):
                handled = await asyncio.to_thread(
                    self.command_handler, text, self._post_command_output
                )
                if not handled:
                    self.post_message(self.CommandOutput("Unknown command. Use /help."))
                self.post_message(self.Finished())
                return
            assert token is not None
            turn = await self._run_turn(text, token)
        except (RunCancelled, asyncio.CancelledError):
            cancel_notice = (
                "Session close cancelled." if self._is_end_command(text) else "Response cancelled."
            )
            self.post_message(self.Finished(notice=cancel_notice, cancelled=True))
            return
        except Exception as error:  # Provider SDKs expose different error types.
            self.post_message(self.Finished(error=error, notice=self.report_failure(error)))
            return
        self.post_message(self.Finished(turn=turn))

    async def _run_end_command(self, token: CancellationToken) -> None:
        end_async = getattr(self.session, "end_async", None)
        assert callable(end_async)
        params = inspect.signature(end_async).parameters
        has_var_kw = any(param.kind is inspect.Parameter.VAR_KEYWORD for param in params.values())
        if "cancellation_token" in params or has_var_kw:
            closed = await end_async(cancellation_token=token)
        else:
            closed = await end_async()
        message = (
            "No active session." if closed is None else "Session closed; transcript preserved."
        )
        self._post_command_output(message)
        if getattr(self.session, "memory_mode", None) is MemoryMode.STANDARD:
            offer = wellbeing_offer(
                checks=self._conversation_store(),
                settings=self._settings_store,
                locale=getattr(self.session, "locale", "en-US") or "en-US",
            )
            if offer:
                self._post_command_output(offer)

    async def _run_turn(self, text: str, token: CancellationToken) -> ChatTurn:
        respond_async = getattr(self.session, "respond_async", None)
        if callable(respond_async):
            params = inspect.signature(respond_async).parameters
            has_var_kw = any(
                param.kind is inspect.Parameter.VAR_KEYWORD for param in params.values()
            )
            kwargs: dict[str, Any] = {}
            if "on_stream" in params or has_var_kw:
                kwargs["on_stream"] = self._post_stream_event
            elif "on_event" in params:
                kwargs["on_event"] = self._post_stream_event
            if "cancellation_token" in params or has_var_kw:
                kwargs["cancellation_token"] = token
            return cast(ChatTurn, await respond_async(text, **kwargs))
        respond_sync = self.session.respond
        params = inspect.signature(respond_sync).parameters
        has_var_kw = any(param.kind is inspect.Parameter.VAR_KEYWORD for param in params.values())
        if "cancellation_token" in params or has_var_kw:
            return await asyncio.to_thread(
                respond_sync,
                text,
                on_event=self._post_stream_event,
                cancellation_token=token,
            )
        return await asyncio.to_thread(
            respond_sync,
            text,
            on_event=self._post_stream_event,
        )

    def _post_message_threadsafe(self, message: Message) -> None:
        if threading.get_ident() == self._thread_id:
            self.post_message(message)
        else:
            self.call_from_thread(self.post_message, message)

    def _post_command_output(self, output: str) -> None:
        self._post_message_threadsafe(self.CommandOutput(output))

    def _post_stream_event(self, event: TurnStreamEvent) -> None:
        self._post_message_threadsafe(self.Streamed(event))

    async def _stop_reply_stream(self) -> None:
        stream = self._reply_stream
        self._reply_stream = None
        if stream is not None:
            with suppress(asyncio.CancelledError):
                await stream.stop()

    def _has_chat_widgets(self) -> bool:
        return self.is_mounted and bool(self.query("#conversation"))

    @on(Streamed)
    async def show_stream(self, message: Streamed) -> None:
        if not self._busy or not self._has_chat_widgets():
            return
        event = message.event
        if event.kind is TurnStreamKind.REPLY:
            self._active_tool_name = None
            await self._handle_reply_stream_event(event.text)
            self._refresh_running_status()
            return
        tool_name, title = _parse_tool_event(event)
        if event.kind is TurnStreamKind.TOOL_INPUT:
            self._active_tool_name = tool_name
        else:
            self._active_tool_name = None
        self._refresh_running_status()
        if self._reply is not None:
            await self._stop_reply_stream()
            await self._reply.remove()
            self._reply = None
            self._streamed_reply_text = ""
        collapsible = Collapsible(
            Static(event.text, classes="tool-body", markup=False),
            title=title,
            collapsed=True,
            classes="message tool",
        )
        await self.query_one("#conversation", VerticalScroll).mount(collapsible)

    async def _handle_reply_stream_event(self, text: str) -> None:
        conversation = self.query_one("#conversation", VerticalScroll)
        if not text:
            await self._stop_reply_stream()
            self._streamed_reply_text = ""
            if self._reply is not None:
                await self._reply.update("")
            return
        if self._reply is None:
            self._reply = Markdown("", classes="message assistant", open_links=True)
            await conversation.mount(self._reply)
            self._reply_stream = Markdown.get_stream(self._reply)
            await self._reply_stream.write(f"**Filo**\n\n{text}")
            self._streamed_reply_text = text
            return
        if self._reply_stream is None:
            self._reply_stream = Markdown.get_stream(self._reply)
            await self._reply_stream.write(f"**Filo**\n\n{text}")
            self._streamed_reply_text = text
            return
        if text.startswith(self._streamed_reply_text):
            delta = text[len(self._streamed_reply_text) :]
            if delta:
                await self._reply_stream.write(delta)
                self._streamed_reply_text = text
            return
        # Rejected attempt replaced the reply without an intermediate empty event.
        await self._stop_reply_stream()
        await self._reply.update("")
        self._reply_stream = Markdown.get_stream(self._reply)
        await self._reply_stream.write(f"**Filo**\n\n{text}")
        self._streamed_reply_text = text

    @on(CommandOutput)
    async def show_command_output(self, message: CommandOutput) -> None:
        if not self._has_chat_widgets():
            return
        await self._mount_static(message.text, "message notice")

    @on(Finished)
    async def finish_submission(self, message: Finished) -> None:
        self._stop_status_timer()
        await self._stop_reply_stream()
        if not self._has_chat_widgets():
            self._busy = False
            self._running_kind = None
            self._cancellation_token = None
            return
        completed_turn: ChatTurn | None = None
        if message.cancelled:
            if self._reply is not None:
                await self._reply.remove()
                self._reply = None
            await self._mount_static(message.notice or "Response cancelled.", "message notice")
        elif message.error is not None:
            if self._reply is not None:
                await self._reply.remove()
                self._reply = None
            await self._mount_static(message.notice, "message error")
        elif message.turn is not None:
            completed_turn = message.turn
            self._last_assistant_reply = message.turn.text
            if self._reply is None:
                self._reply = Markdown(
                    f"**Filo**\n\n{message.turn.text}",
                    classes="message assistant",
                    open_links=True,
                )
                await self.query_one("#conversation", VerticalScroll).mount(self._reply)
            elif self._streamed_reply_text != message.turn.text:
                await self._reply.update(f"**Filo**\n\n{message.turn.text}")
            if message.turn.notice:
                await self._mount_static(message.turn.notice, "message notice")
        self._reply = None
        self._streamed_reply_text = ""
        self._busy = False
        self._running_kind = None
        self._cancellation_token = None
        self._turn_started_at = None
        self._active_tool_name = None
        input_widget = self.query_one("#input", ChatInput)
        input_widget.disabled = False
        input_widget.focus()
        self.query_one("#status", Static).update(self._context_status(completed_turn))
        self._schedule_pending_consolidations()

    def _schedule_pending_consolidations(self) -> None:
        pending = getattr(self.session, "pending_consolidation_ids", ())
        consolidate_async = getattr(self.session, "consolidate_session_by_id_async", None)
        consolidate_sync = getattr(self.session, "consolidate_session_by_id", None)
        if not pending or (not callable(consolidate_async) and not callable(consolidate_sync)):
            return
        for session_id in list(pending):
            if session_id in self._consolidation_in_flight:
                continue
            self._consolidation_in_flight.add(session_id)
            token = CancellationToken()
            self._consolidation_tokens[session_id] = token
            task = asyncio.create_task(
                self._run_background_consolidation(
                    consolidate_async if callable(consolidate_async) else None,
                    consolidate_sync if callable(consolidate_sync) else None,
                    session_id,
                    token,
                )
            )
            self._consolidation_tasks.add(task)
            task.add_done_callback(
                lambda finished, sid=session_id: self._cleanup_consolidation(finished, sid)
            )

    def _cleanup_consolidation(self, task: asyncio.Task[None], session_id: str) -> None:
        self._consolidation_tasks.discard(task)
        self._consolidation_in_flight.discard(session_id)
        self._consolidation_tokens.pop(session_id, None)

    async def _run_background_consolidation(
        self,
        consolidate_async: Callable[..., Any] | None,
        consolidate_sync: Callable[[str], object] | None,
        session_id: str,
        token: CancellationToken,
    ) -> None:
        try:
            if consolidate_async is not None:
                params = inspect.signature(consolidate_async).parameters
                has_var_kw = any(
                    param.kind is inspect.Parameter.VAR_KEYWORD for param in params.values()
                )
                if "cancellation_token" in params or has_var_kw:
                    await consolidate_async(session_id, cancellation_token=token)
                else:
                    await consolidate_async(session_id)
            elif consolidate_sync is not None:
                await asyncio.to_thread(consolidate_sync, session_id)
        except RunCancelled:
            return
        except asyncio.CancelledError:
            raise
        except Exception:
            # Consolidation failure is recorded by ChatSession on the closed session record.
            return

    async def _mount_message(self, role: str, content: str, *, scroll: bool = False) -> None:
        if role == "assistant":
            widget = Markdown(
                f"**Filo**\n\n{content}",
                classes="message assistant",
                open_links=True,
            )
            await self.query_one("#conversation", VerticalScroll).mount(widget)
        else:
            await self._mount_static(f"You\n\n{content}", "message user", scroll=scroll)
            return
        if scroll:
            self._scroll_end()

    async def _mount_static(self, content: str, classes: str, *, scroll: bool = False) -> None:
        await self.query_one("#conversation", VerticalScroll).mount(
            Static(content, classes=classes, markup=False)
        )
        if scroll:
            self._scroll_end()

    def _start_status_timer(self) -> None:
        self._stop_status_timer()
        self._status_timer = self.set_interval(0.5, self._refresh_running_status)

    def _stop_status_timer(self) -> None:
        if self._status_timer is not None:
            self._status_timer.stop()
            self._status_timer = None

    def _refresh_running_status(self) -> None:
        if not self._busy or not self._has_chat_widgets():
            return
        elapsed = int(max(0.0, time.monotonic() - (self._turn_started_at or time.monotonic())))
        if self._cancellation_token is not None and self._cancellation_token.cancelled:
            label = f"Cancelling… · {elapsed}s"
        elif self._running_kind == "command":
            label = f"Running command… · {elapsed}s"
        elif self._running_kind == "end":
            label = f"Closing session… · {elapsed}s · Esc cancel"
        elif self._active_tool_name:
            label = f"Tool: {self._active_tool_name} · {elapsed}s · Esc cancel"
        else:
            label = f"Thinking… · {elapsed}s · Esc cancel"
        self.query_one("#status", Static).update(label)

    def _context_status(self, turn: ChatTurn | None = None) -> str:
        active = self._conversation_store().active_session()
        if active is None:
            parts = ["Ready", "no active session"]
        else:
            parts = [
                "Ready",
                f"context {active.last_context_tokens}/{self.session.context_window_tokens} tokens",
            ]
        if turn is not None:
            total_tokens = turn.input_tokens + turn.output_tokens
            if total_tokens > 0:
                parts.append(f"{total_tokens} tok")
            if turn.cache_read_tokens > 0 and turn.input_tokens > 0:
                cache_pct = min(100, round(100 * turn.cache_read_tokens / turn.input_tokens))
                parts.append(f"cache {cache_pct}%")
            if turn.cost_usd is not None and turn.cost_usd > 0:
                parts.append(f"${turn.cost_usd:.4f}")
        return " · ".join(parts)

    def _scroll_end(self) -> None:
        self.query_one("#conversation", VerticalScroll).scroll_end(animate=False)

    def action_cancel_turn(self) -> None:
        if not self._busy or self._cancellation_token is None:
            return
        if not self._cancellation_token.cancelled:
            self._cancellation_token.cancel()
            self._refresh_running_status()

    def action_copy_last_reply(self) -> None:
        if not self._last_assistant_reply:
            self.notify("No assistant reply to copy yet.", severity="warning")
            return
        self.copy_to_clipboard(self._last_assistant_reply)
        self.notify("Copied latest reply to clipboard.")

    def action_safe_quit(self) -> None:
        if self._busy:
            hint = (
                "Wait for the current response to finish, or press Esc to cancel."
                if self._cancellation_token is not None
                else "Wait for the current command to finish."
            )
            self.notify(hint, severity="warning")
            return
        self.exit()

    def action_page_up(self) -> None:
        self.query_one("#conversation", VerticalScroll).scroll_page_up()

    def action_page_down(self) -> None:
        self.query_one("#conversation", VerticalScroll).scroll_page_down()
