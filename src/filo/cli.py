"""Minimal command-line interface for chat and user-controlled memory."""

import argparse
import errno
import ipaddress
import json
import os
import re
import secrets
import stat
import sys
import threading
from collections.abc import AsyncGenerator, Callable, Generator, Sequence
from contextlib import asynccontextmanager, contextmanager, nullcontext, suppress
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, cast
from urllib.parse import urlsplit

os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
os.environ.setdefault("PYDANTIC_AI_NO_BANNER", "1")

import httpx2
import questionary
from huggingface_hub import HfApi, scan_cache_dir, snapshot_download
from huggingface_hub.errors import CacheNotFound
from pydantic_ai import Embedder, RunContext
from pydantic_ai.embeddings import (
    EmbeddingModel,
    EmbeddingResult,
    EmbeddingSettings,
    infer_embedding_model,
)
from pydantic_ai.embeddings.result import EmbedInputType
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import ModelMessage, ModelResponse
from pydantic_ai.models import (
    Model,
    ModelRequestParameters,
    StreamedResponse,
    lookup_context_window,
)
from pydantic_ai.models.anthropic import AnthropicModel, AnthropicModelSettings
from pydantic_ai.models.google import GoogleModel, GoogleModelSettings
from pydantic_ai.models.ollama import OllamaModel
from pydantic_ai.models.openai import (
    OpenAIChatModel,
    OpenAIChatModelSettings,
    OpenAIResponsesModel,
    OpenAIResponsesModelSettings,
)
from pydantic_ai.models.openrouter import OpenRouterModel, OpenRouterModelSettings
from pydantic_ai.providers.anthropic import AnthropicProvider
from pydantic_ai.providers.deepseek import DeepSeekProvider
from pydantic_ai.providers.google import GoogleProvider
from pydantic_ai.providers.ollama import OllamaProvider
from pydantic_ai.providers.openai import OpenAIProvider
from pydantic_ai.providers.openrouter import OpenRouterProvider
from pydantic_ai.settings import ModelSettings, merge_model_settings
from rich.console import Console
from rich.live import Live

from filo import telegram_service
from filo._fs import atomic_write_text, is_owner_only, restrict_owner_only
from filo.auth import (
    AuthError,
    codex_model,
    credential_lock,
    load_credential,
    login_codex,
    logout_codex,
)
from filo.chat import (
    MAX_CONTEXT_WINDOW_TOKENS,
    MAX_REQUEST_OUTPUT_TOKENS,
    MIN_CONTEXT_WINDOW_TOKENS,
    ChatSession,
    TurnStreamEvent,
    TurnStreamKind,
    crisis_resources,
)
from filo.failures import _PROVIDER_ALIASES, SetupProblem, classify
from filo.memory import (
    ClaimCorrection,
    ClaimFit,
    HypothesisReview,
    MemoryMode,
    MemoryStore,
    RetentionPolicy,
)
from filo.memory import (
    MemoryError as MemoryStoreError,
)
from filo.process_lock import LockHeld, exclusive_lock
from filo.protocol import ProtocolError, ProtocolPack
from filo.recap import DEFAULT_RECAP_WEEKS, build_recap, render_recap
from filo.telegram import TELEGRAM_SECRET, TelegramBot, TelegramChannel, TelegramError
from filo.wellbeing import trend_lines, wellbeing_command, wellbeing_offer

PACKAGE_PROTOCOL = Path(__file__).resolve().parent / "protocols" / "transdiagnostic"
REPOSITORY_PROTOCOL = Path(__file__).resolve().parents[2] / "protocols" / "transdiagnostic"
DEFAULT_PROTOCOL = PACKAGE_PROTOCOL if PACKAGE_PROTOCOL.is_dir() else REPOSITORY_PROTOCOL
DEFAULT_CODEX_MODEL = "codex:gpt-6.2-sol"
TELEGRAM_POLLER_LOCK = "telegram-poller.lock"
DEFAULT_EMBEDDING_REPO = "Qwen/Qwen3-Embedding-0.6B"
DEFAULT_EMBEDDING_REVISION = "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"
DEFAULT_EMBEDDING_MODEL = (
    f"sentence-transformers:{DEFAULT_EMBEDDING_REPO}@{DEFAULT_EMBEDDING_REVISION}"
)
PROVIDER_SECRETS = {
    "openai:": ("openai_api_key", "OPENAI_API_KEY", "OpenAI API key"),
    "anthropic:": ("anthropic_api_key", "ANTHROPIC_API_KEY", "Anthropic API key"),
    "google:": ("google_api_key", "GOOGLE_API_KEY", "Google API key"),
    "openrouter:": ("openrouter_api_key", "OPENROUTER_API_KEY", "OpenRouter API key"),
    "deepseek:": ("deepseek_api_key", "DEEPSEEK_API_KEY", "DeepSeek API key"),
}
LOCAL_PREFIX = "local:"
LOCAL_BASE_URL_ENV = "FILO_LOCAL_BASE_URL"
LOCAL_BASE_URL_DEFAULT = "http://localhost:8080/v1"
LOCAL_API_KEY_ENV = "FILO_LOCAL_API_KEY"
LOCAL_REASONING_EFFORT_ENV = "FILO_LOCAL_REASONING_EFFORT"
OLLAMA_PREFIX = "ollama:"
OLLAMA_BASE_URL_ENV = "OLLAMA_BASE_URL"
OLLAMA_BASE_URL_DEFAULT = "http://localhost:11434/v1"
OPENROUTER_MODELS_URL = "https://openrouter.ai/api/v1/models"
HTTP_PROBE_TIMEOUT_SECONDS = 2.0
TIER_1_MODELS: tuple[tuple[str, str], ...] = (
    ("Tier 1 (Evaluated Alpha) · ChatGPT Plus/Pro — GPT-6.2 Sol", DEFAULT_CODEX_MODEL),
)
TIER_2_MODELS: tuple[tuple[str, str], ...] = (
    (
        "Tier 2 (API key — unevaluated) · Anthropic — Claude Sonnet 5.6",
        "anthropic:claude-sonnet-5-6",
    ),
    (
        "Tier 2 (API key — unevaluated) · Anthropic — Claude Opus 5.6",
        "anthropic:claude-opus-5-6",
    ),
    ("Tier 2 (API key — unevaluated) · OpenAI — GPT-6.2 Sol", "openai:gpt-6.2-sol"),
    (
        "Tier 2 (API key — unevaluated) · Google Gemini — Gemini 4 Carbon",
        "google:gemini-4-carbon",
    ),
    (
        "Tier 2 (API key — unevaluated) · Google Gemini — Gemini Helium",
        "google:gemini-helium",
    ),
    (
        "Tier 2 (API key — unevaluated) · OpenRouter — Claude Sonnet 5.6",
        "openrouter:anthropic/claude-sonnet-5-6",
    ),
    ("Tier 2 (API key — unevaluated) · DeepSeek — DeepSeek Chat", "deepseek:deepseek-chat"),
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="filo", description="Experimental AI conversation CLI")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(os.getenv("FILO_DATA_DIR", Path.home() / ".filo")),
        help="Encrypted local memory directory (default: ~/.filo)",
    )
    parser.add_argument(
        "--protocol",
        type=Path,
        default=Path(os.getenv("FILO_PROTOCOL_PATH", DEFAULT_PROTOCOL)),
        help="Protocol pack directory",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    commands.add_parser("setup", help="Configure the harness interactively")

    chat = commands.add_parser("chat", help="Start an interactive conversation")
    chat.add_argument("--model")
    chat.add_argument("--locale", choices=("en-US", "it-IT"))
    chat.add_argument("--context-window-tokens", type=_context_window_tokens)
    chat.add_argument("--memory-mode", type=_memory_mode_arg, choices=tuple(MemoryMode))
    chat.add_argument(
        "--plain",
        action="store_true",
        help="Use the line-oriented interface instead of the full-screen TUI",
    )

    telegram = commands.add_parser("telegram", help="Run a private single-user Telegram bot")
    telegram.add_argument("--model")
    telegram.add_argument("--locale", choices=("en-US", "it-IT"))
    telegram.add_argument("--allowed-user-id", type=int)
    telegram.add_argument("--context-window-tokens", type=_context_window_tokens)
    telegram.add_argument("--memory-mode", type=_memory_mode_arg, choices=tuple(MemoryMode))
    telegram.add_argument(
        telegram_service.BACKGROUND_LOG_FLAG,
        action="store_true",
        help=argparse.SUPPRESS,
    )

    service = commands.add_parser(
        "telegram-service",
        help="Run Telegram automatically as a per-user background service",
    )
    service_commands = service.add_subparsers(dest="service_command", required=True)
    service_commands.add_parser("install", help="Install and start the service")
    service_commands.add_parser("status", help="Show installation and runtime status")
    service_commands.add_parser("restart", help="Restart the installed service")
    service_commands.add_parser("uninstall", help="Stop and remove the service")

    auth = commands.add_parser("auth", help="Manage experimental ChatGPT Codex login")
    auth_commands = auth.add_subparsers(dest="auth_command", required=True)
    auth_commands.add_parser("login")
    auth_commands.add_parser("status")
    auth_commands.add_parser("logout")

    memory = commands.add_parser("memory", help="Inspect or edit longitudinal memory")
    memory_commands = memory.add_subparsers(dest="memory_command", required=True)
    memory_commands.add_parser("show")
    memory_commands.add_parser("case")
    memory_commands.add_parser("sessions")
    memory_commands.add_parser("interventions")
    recap = memory_commands.add_parser("recap", help="Recurring themes and changes, from records")
    recap.add_argument("--weeks", type=int, default=DEFAULT_RECAP_WEEKS)
    memory_commands.add_parser("wellbeing", help="Your optional WHO-5 checks and their trend")
    review = memory_commands.add_parser("review")
    review.add_argument("id")
    review.add_argument(
        "fit",
        choices=(
            ClaimFit.FITS,
            ClaimFit.PARTLY_FITS,
            ClaimFit.DOES_NOT_FIT,
            ClaimFit.UNSURE,
        ),
    )
    review.add_argument("evidence")
    correct = memory_commands.add_parser("correct")
    correct.add_argument("id")
    correct.add_argument("text")
    forget = memory_commands.add_parser("forget")
    forget.add_argument("id")
    model = memory_commands.add_parser("model", help="Manage the local embedding model")
    model_commands = model.add_subparsers(dest="model_command", required=True)
    model_commands.add_parser("status")
    model_commands.add_parser("verify")
    model_commands.add_parser("install")
    remove_model = model_commands.add_parser("remove")
    remove_model.add_argument("--yes", action="store_true")

    export = commands.add_parser("export", help="Export decrypted user-owned data as JSON")
    export.add_argument("--output", type=Path)
    delete = commands.add_parser("delete-data", help="Delete conversation and structured memory")
    delete.add_argument("--yes", action="store_true")
    delete_session = commands.add_parser("delete-session", help="Delete one local session")
    delete_session.add_argument("id")
    delete_before = commands.add_parser("delete-before", help="Delete sessions before an ISO date")
    delete_before.add_argument("date", type=datetime.fromisoformat)
    privacy = commands.add_parser("privacy", help="Inspect or set the default memory mode")
    privacy_commands = privacy.add_subparsers(dest="privacy_command", required=True)
    privacy_commands.add_parser("show")
    privacy_set = privacy_commands.add_parser("set-default")
    privacy_set.add_argument("mode", type=_memory_mode_arg, choices=tuple(MemoryMode))
    retention = commands.add_parser("retention", help="Manage local retention")
    retention_commands = retention.add_subparsers(dest="retention_command", required=True)
    retention_commands.add_parser("show")
    retention_set = retention_commands.add_parser("set")
    retention_set.add_argument("--raw-message-days", type=_optional_days)
    retention_set.add_argument("--session-summary-days", type=_optional_days)
    retention_set.add_argument("--stale-hypothesis-days", type=_optional_days)
    retention_commands.add_parser("dry-run")
    retention_commands.add_parser("apply")
    commands.add_parser("doctor", help="Check local configuration without contacting a model")

    protocol = commands.add_parser("protocol", help="Protocol-pack utilities")
    protocol_commands = protocol.add_subparsers(dest="protocol_command", required=True)
    validate = protocol_commands.add_parser("validate")
    validate.add_argument("path", nargs="?", type=Path)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    use_background_log = args.command == "telegram" and bool(getattr(args, "background_log", False))
    with _background_log_context(args.data_dir) if use_background_log else nullcontext():
        try:
            return _main(args)
        except MemoryStoreError as error:
            print(f"Memory error: {error}")
            return 2


def _main(args: argparse.Namespace) -> int:
    try:
        pack = ProtocolPack.load(args.protocol)
    except ProtocolError as error:
        print(f"Protocol error: {error}")
        return 2

    if args.command == "protocol":
        path = args.path or args.protocol
        try:
            validated = ProtocolPack.load(path)
        except ProtocolError as error:
            print(f"Protocol error: {error}")
            return 2
        categories: dict[str, int] = {}
        for skill in validated.manifest.skills:
            categories[skill.category] = categories.get(skill.category, 0) + 1
        print(f"Protocol ID: {validated.id}")
        print(f"Status: {validated.status}")
        print(f"Population: {validated.manifest.population}")
        print(f"Skills: {len(validated.skill_ids)}")
        print(
            "Categories: "
            + ", ".join(f"{name}={count}" for name, count in sorted(categories.items()))
        )
        print(f"Reviewers: {len(validated.manifest.reviewers)}")
        print(f"Next review: {validated.manifest.next_review or 'not scheduled'}")
        print("Hash validation: OK")
        return 0

    if args.command == "memory" and args.memory_command == "model":
        return _memory_model(args)

    database_exists = (args.data_dir / "filo.db").exists()
    if args.command == "telegram-service":
        return _telegram_service(args, database_exists)
    if args.command == "doctor":
        store = MemoryStore(args.data_dir) if database_exists else None
        state = store.load_app_state() if store else None
        model = (state.default_model if state else None) or "not configured"
        memory = "initialized" if database_exists else "not initialized"
        print(f"Protocol: {pack.id} ({pack.status})")
        print(f"Memory: {args.data_dir} ({memory})")
        if database_exists or (args.data_dir / "memory.key").exists():
            print(f"File permissions: {_permission_hygiene_report(args.data_dir)}")
        print(f"Model: {model}")
        if state and state.default_model:
            print(
                "Conversation context: "
                f"{state.default_context_window_tokens or MAX_CONTEXT_WINDOW_TOKENS} tokens"
            )
            key_report = _provider_key_report(store, state.default_model)
            if key_report is not None:
                print(f"Provider API key: {key_report}")
        semantic_configuration = (
            "configured"
            if state and state.embedding_model == DEFAULT_EMBEDDING_MODEL
            else "run `filo setup`"
        )
        _, cached_model, cache_warnings = _embedding_cache_info()
        semantic_model = (
            "installed"
            if _embedding_revision(cached_model) and not cache_warnings
            else "corrupted"
            if cache_warnings
            else "not installed"
        )
        print(f"Semantic memory: {semantic_configuration}")
        print(f"Semantic model: {semantic_model}")
        if store:
            print(f"ChatGPT login: {_login_report(store)}")
        telegram = "configured" if store and _telegram_config(store) else "not configured"
        print(f"Telegram: {telegram}")
        if telegram == "configured":
            print(f"Telegram service: {_service_report()}")
            linger = telegram_service.linux_linger_status()
            if linger is True:
                print("Linux systemd linger: enabled")
            elif linger is False:
                print(
                    "Linux systemd linger: disabled — run `loginctl enable-linger` so the "
                    "Telegram service keeps running after logout."
                )
            legacy = telegram_service.legacy_definition()
            if legacy is not None:
                print(
                    f"Old Therapist Telegram service found at {legacy}: run "
                    "`thera telegram-service uninstall` (or remove that file and stop it) so "
                    "only one listener polls the bot."
                )
        if model.startswith(LOCAL_PREFIX):
            print(f"Local server: {_local_endpoint_report()}")
        elif model.startswith(OLLAMA_PREFIX):
            print(f"Ollama server: {_ollama_endpoint_report()}")
        failure = store.last_failure() if store else None
        print(
            "Last failed turn: "
            + (
                f"{failure['kind']} ({failure['error_class']}) at {failure['at']}"
                if failure
                else "none recorded"
            )
        )
        return 0

    if args.command == "setup" and not _prepare_semantic_memory():
        return 2
    store = MemoryStore(args.data_dir)
    if args.command == "setup":
        return _setup(store, args)
    if args.command == "auth":
        return _auth(args, store)
    if args.command == "privacy":
        state = store.load_app_state()
        if args.privacy_command == "show":
            print(f"Default memory mode: {state.default_memory_mode.value}")
            print("Changing mode does not delete previously stored data.")
            return 0
        state.default_memory_mode = MemoryMode(args.mode)
        store.save_app_state(state)
        print(f"Default memory mode set to {state.default_memory_mode.value}.")
        return 0
    if args.command == "retention":
        return _retention(args, store)
    if args.command == "delete-session":
        if not store.delete_session(args.id):
            print("Session not found.")
            return 1
        print(f"Session {args.id} deleted locally.")
        return 0
    if args.command == "delete-before":
        result = store.delete_before(args.date)
        print(
            f"Deleted {result['sessions']} session(s) and {result['wellbeing_checks']} wellbeing "
            f"check(s) before {args.date.isoformat()}."
        )
        return 0
    if args.command == "telegram":
        token_payload = store.load_secret(TELEGRAM_SECRET)
        allowed_user_id = args.allowed_user_id or store.load_app_state().telegram_allowed_user_id
        if not token_payload or not allowed_user_id or allowed_user_id <= 0:
            print("Telegram is not configured. Run `filo setup`.")
            return 2
        try:
            # Two pollers on one bot token steal each other's updates.
            with exclusive_lock(args.data_dir / TELEGRAM_POLLER_LOCK, wait=False):
                return _conversation(args, store, pack)
        except LockHeld:
            print(
                "Another Filo Telegram listener is already running for this data directory, "
                "for example the background service (`filo telegram-service status`). "
                "Only one listener can poll the bot."
            )
            return 2
    if args.command == "chat":
        return _conversation(args, store, pack)
    if args.command == "memory":
        return _memory(args, store)
    if args.command == "export":
        content = json.dumps(store.export(), ensure_ascii=False, separators=(",", ":"))
        if args.output:
            _write_export_output(args.output, content + "\n")
            print(f"Exported to {args.output}")
        else:
            print(content)
        return 0
    if args.command == "delete-data":
        confirmed = (
            args.yes
            or input("Delete all local conversation and memory data? [y/N] ").lower() == "y"
        )
        if not confirmed:
            print("Cancelled.")
            return 1
        # A refresh in flight in a running listener would otherwise save the
        # ChatGPT credential back after it was deleted.
        with credential_lock(store):
            store.delete_all()
        print("Local conversation and memory data deleted.")
        return 0
    return 2


def _conversation(args: argparse.Namespace, store: MemoryStore, pack: ProtocolPack) -> int:
    state = store.load_app_state()
    listener = args.command == "telegram"
    if listener:
        # A background listener that exits on a configuration problem is restarted into the same
        # problem. It keeps answering instead, and each turn reports what to fix until it is.
        embedder = Embedder(_LocalEmbeddingModel(store))
    else:
        if state.embedding_model != DEFAULT_EMBEDDING_MODEL:
            print("Semantic memory is not configured. Run `filo setup`.")
            return 2
        try:
            embedder = _default_embedder(local_files_only=True)
            if _uses_tui(args):
                _verify_embedding_inference(embedder)
        except Exception as error:
            print(
                f"Semantic memory is unavailable ({type(error).__name__}). "
                "Run `filo memory model install`."
            )
            return 2
    store = MemoryStore(args.data_dir, embedding_model=DEFAULT_EMBEDDING_MODEL, embedder=embedder)
    selected_model = args.model or state.default_model
    if not selected_model and (listener or load_credential(store)):
        selected_model = DEFAULT_CODEX_MODEL
    if not selected_model:
        print("Missing model. Run `filo setup` or pass --model.")
        return 2
    locale = args.locale or state.default_locale or "en-US"
    try:
        model = _conversation_model(store, selected_model, check_login=not listener)
    except AuthError as error:
        print(f"Authentication error: {error}")
        return 2
    except (ValueError, UserError) as error:
        print(f"Configuration error: {error}")
        return 2
    model_context_window = (
        state.default_context_window_tokens if selected_model == state.default_model else None
    ) or _model_context_window(selected_model)
    context_window_tokens = min(
        args.context_window_tokens or model_context_window,
        model_context_window,
        MAX_CONTEXT_WINDOW_TOKENS,
    )
    memory_mode = MemoryMode(args.memory_mode or state.default_memory_mode)
    if memory_mode is not MemoryMode.EPHEMERAL:
        store.apply_retention(state.retention_policy)
    conversation_store = (
        MemoryStore(
            embedding_model=DEFAULT_EMBEDDING_MODEL,
            embedder=embedder,
            ephemeral=True,
        )
        if memory_mode is MemoryMode.EPHEMERAL
        else store
    )
    use_tui = args.command == "chat" and _uses_tui(args)
    try:
        session = ChatSession(
            model,
            pack,
            conversation_store,
            locale,
            context_window_tokens=context_window_tokens,
            memory_mode=memory_mode,
            deletion_epoch=store.telegram_output_epoch,
            defer_consolidation=use_tui,
            configured_model=selected_model,
        )
    except ValueError as error:
        print(f"Context configuration error: {error}")
        return 2
    if args.command == "chat":
        if not use_tui:
            return _chat(session, store)
        return _chat_tui(session, store, conversation_store)
    token_payload = store.load_secret(TELEGRAM_SECRET)
    allowed_user_id = args.allowed_user_id or state.telegram_allowed_user_id
    assert token_payload and allowed_user_id  # checked before the poller lock
    token = token_payload.decode()
    try:
        with TelegramBot(token) as bot:
            TelegramChannel(
                bot,
                session,
                conversation_store,
                allowed_user_id,
                configuration_store=store,
            ).run()
    except TelegramError as error:
        print(f"Telegram startup error: {error}")
        return 2
    except KeyboardInterrupt:
        print()
    return 0


def _telegram_service(args: argparse.Namespace, database_exists: bool) -> int:
    try:
        if args.service_command == "status":
            current = telegram_service.status()
            print(f"Installed: {'yes' if current.installed else 'no'}")
            print(f"Running: {'yes' if current.running else 'no'}")
            if current.detail:
                print(current.detail)
            return 0 if current.running else 1
        if args.service_command == "uninstall":
            removed = telegram_service.uninstall(data_dir=args.data_dir.resolve())
            print(
                "Telegram background service removed."
                if removed
                else "Telegram background service was not installed."
            )
            return 0
        if args.service_command == "restart":
            telegram_service.restart()
            print("Telegram background service restarted.")
            return 0
        if not database_exists:
            print("Telegram is not configured. Run `filo setup` first.")
            return 2
        store = MemoryStore(args.data_dir)
        state = store.load_app_state()
        if (
            not _telegram_config(store)
            or not state.default_model
            or state.embedding_model != DEFAULT_EMBEDDING_MODEL
        ):
            print("Telegram is not fully configured. Run `filo setup` first.")
            return 2
        path = _install_telegram_service(args)
        print(f"Telegram background service installed and started: {path}")
        print("Use `filo telegram-service status` to inspect it.")
        return 0
    except telegram_service.TelegramServiceError as error:
        print(f"Telegram service error: {error}")
        return 2


def _install_telegram_service(args: argparse.Namespace) -> Path | str:
    executable = Path(sys.argv[0]).resolve()
    if not executable.is_file():
        # Windows console-script launchers report argv[0] without their .exe suffix.
        executable = executable.with_name(f"{executable.name}.exe")
    if not executable.is_file() or not os.access(executable, os.X_OK):
        raise telegram_service.TelegramServiceError(
            "Cannot locate the `filo` executable. Install the project and try again."
        )
    command = [
        str(executable),
        "--data-dir",
        str(args.data_dir.resolve()),
        "--protocol",
        str(args.protocol.resolve()),
        "telegram",
    ]
    try:
        environment = {
            LOCAL_BASE_URL_ENV: _local_base_url(),
            OLLAMA_BASE_URL_ENV: _ollama_base_url(),
            # Service output goes to a file, where Python block-buffers it and
            # diagnostics surface minutes late or vanish on a crash.
            "PYTHONUNBUFFERED": "1",
        }
    except ValueError as error:
        raise telegram_service.TelegramServiceError(str(error)) from error
    return telegram_service.install(
        command,
        args.data_dir.resolve(),
        environment=environment,
    )


def _setup(store: MemoryStore, args: argparse.Namespace) -> int:
    state = store.load_app_state()
    loaded = state.model_copy(deep=True)
    install_background = False
    try:
        model = _select_model()
        provider_secret = _prompt_provider_secret(store, model)
        if provider_secret is False:
            return 2
        locale = _ask(
            questionary.select(
                "Conversation language",
                choices=[
                    questionary.Choice("English", value="en-US"),
                    questionary.Choice("Italian", value="it-IT"),
                ],
                default=state.default_locale or "en-US",
            )
        )
        model_context_window = _model_context_window(model)
        if model_context_window < MIN_CONTEXT_WINDOW_TOKENS:
            print(
                f"The selected model exposes only {model_context_window} context tokens; "
                f"at least {MIN_CONTEXT_WINDOW_TOKENS} are required."
            )
            return 2
        current_context_window = (
            state.default_context_window_tokens if model == state.default_model else None
        )
        context_window_tokens = int(
            _ask(
                questionary.text(
                    "Conversation context window (tokens)",
                    default=str(
                        min(
                            current_context_window or model_context_window,
                            model_context_window,
                        )
                    ),
                    instruction=(
                        f"Allowed range: {MIN_CONTEXT_WINDOW_TOKENS}-"
                        f"{model_context_window} for {model}"
                    ),
                    validate=lambda value: (
                        value.strip().isdecimal()
                        and MIN_CONTEXT_WINDOW_TOKENS <= int(value.strip()) <= model_context_window
                    ),
                )
            ).strip()
        )

        has_telegram = _telegram_config(store)
        configure_telegram = _ask(_yes_no_select("Configure Telegram?", default=has_telegram))
        if configure_telegram:
            token = _ask(
                questionary.password(
                    "Telegram bot token",
                    instruction="Leave blank to keep the current token",
                )
            ).strip()
            token_payload = token.encode() if token else store.load_secret(TELEGRAM_SECRET)
            if not token_payload:
                print("A Telegram bot token is required.")
                return 2
            current_id = state.telegram_allowed_user_id
            if token or not current_id:
                try:
                    # Pairing polls the bot too; a running listener would take its updates.
                    with exclusive_lock(store.directory / TELEGRAM_POLLER_LOCK, wait=False):
                        user_id, update_offset = _pair_telegram_user(token_payload.decode())
                except LockHeld:
                    print(
                        "A Filo Telegram listener is running. Stop it first "
                        "(`filo telegram-service uninstall`, or Ctrl-C in `filo telegram`), "
                        "then run `filo setup` again."
                    )
                    return 2
                except TelegramError as error:
                    print(f"Telegram setup error: {error}")
                    return 2
                state.telegram_update_offset = update_offset
            else:
                user_id = current_id
            state.telegram_allowed_user_id = user_id
            install_background = _ask(
                _yes_no_select(
                    "Install and start Telegram as a background service?",
                    default=False,
                )
            )
        else:
            token_payload = None

        state.default_model = model
        state.default_context_window_tokens = context_window_tokens
        state.default_locale = locale
        state.embedding_model = DEFAULT_EMBEDDING_MODEL
        if model.startswith("codex:") and not load_credential(store):
            login_now = _ask(_yes_no_select("Log in with ChatGPT now?", default=True))
            if login_now:
                try:
                    login_codex(store)
                except AuthError as error:
                    print(f"Authentication error: {error}")
                    return 2
        with store.transaction():
            if provider_secret:
                store.save_secret(*provider_secret)
            if token_payload:
                store.save_secret(TELEGRAM_SECRET, token_payload)
            # Setup can sit at a prompt for minutes while a listener keeps
            # writing its offset and consent, so only the fields setup changed
            # are applied to the state as it is now.
            current = store.load_app_state()
            for field in type(state).model_fields:
                if getattr(state, field) != getattr(loaded, field):
                    setattr(current, field, getattr(state, field))
            store.save_app_state(current)
    except (EOFError, KeyboardInterrupt):
        print("\nSetup cancelled.")
        return 1

    print(f"Configuration saved securely in {store.directory}.")
    telegram = "configured" if _telegram_config(store) else "skipped"
    print(f"Model: {model}; locale: {locale}; Telegram: {telegram}")
    if install_background:
        try:
            path = _install_telegram_service(args)
        except telegram_service.TelegramServiceError as error:
            print(f"Telegram service error: {error}")
            print("Configuration was saved; retry with `filo telegram-service install`.")
            return 2
        print(f"Telegram background service installed and started: {path}")
    if model.startswith("codex:") and not load_credential(store):
        print("Next: run `filo auth login` for ChatGPT Codex access.")
    return 0


def _select_model() -> str:
    local_models = _local_model_names()
    choices = [
        questionary.Choice(
            f"Tier 3 (Local — unevaluated) · Local server — {name}",
            value=f"{LOCAL_PREFIX}{name}",
        )
        for name in local_models
    ]
    choices.extend(questionary.Choice(label, value=value) for label, value in TIER_1_MODELS)
    choices.extend(questionary.Choice(label, value=value) for label, value in TIER_2_MODELS)
    choices.append(
        questionary.Choice(
            "Tier 3 (Local — unevaluated) · Ollama — local model",
            value=OLLAMA_PREFIX,
        )
    )
    default = choices[0].value
    selected = _ask(
        questionary.select(
            "Model provider",
            choices=choices,
            default=default,
        )
    )
    if selected == OLLAMA_PREFIX:
        raw_model_name = _ask(
            questionary.text(
                "Ollama model name",
                instruction="For example: qwen3:8b or llama3.3",
                validate=lambda value: bool(_strip_ollama_prefix(value)),
            )
        )
        return f"{OLLAMA_PREFIX}{_strip_ollama_prefix(raw_model_name)}"
    return selected


def _strip_ollama_prefix(value: str) -> str:
    cleaned = value.strip()
    while cleaned.lower().startswith(OLLAMA_PREFIX):
        cleaned = cleaned[len(OLLAMA_PREFIX) :].strip()
    return cleaned


def _write_export_output(path: Path, text: str) -> None:
    """Write export JSON atomically for regular files, or directly for non-regular targets."""
    try:
        file_stat = path.stat()
    except FileNotFoundError:
        file_stat = None
    if file_stat is not None and not stat.S_ISREG(file_stat.st_mode):
        with path.open("w", encoding="utf-8") as handle:
            handle.write(text)
        return
    atomic_write_text(path, text, encoding="utf-8")


def _load_background_env(data_dir: Path) -> None:
    """Load non-secret service environment defaults saved alongside Windows Task Scheduler."""
    env_path = data_dir / telegram_service.WINDOWS_ENV_FILE
    if not env_path.is_file():
        return
    try:
        payload = json.loads(env_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return
    if not isinstance(payload, dict):
        return
    for key, value in payload.items():
        if not isinstance(key, str) or not isinstance(value, str):
            continue
        if not value or any(character in f"{key}{value}" for character in "\0\r\n"):
            continue
        if not telegram_service._ENV_NAME_RE.fullmatch(key):
            continue
        if telegram_service._is_secret_env_name(key):
            continue
        if telegram_service._has_url_credentials_or_query(value):
            continue
        os.environ.setdefault(key, value)


@contextmanager
def _background_log_context(data_dir: Path) -> Generator[None, None, None]:
    """Load Windows background-service env and redirect stdio to an owner-only log file."""
    _load_background_env(data_dir)
    data_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    restrict_owner_only(data_dir, is_dir=True)
    log_path = data_dir / telegram_service.LOG_FILE_NAME
    with log_path.open("a", encoding="utf-8", buffering=1) as log_handle:
        restrict_owner_only(log_path)
        previous_stdout = sys.stdout
        previous_stderr = sys.stderr
        sys.stdout = log_handle
        sys.stderr = log_handle
        try:
            yield
        finally:
            with suppress(OSError):
                log_handle.flush()
            sys.stdout = previous_stdout
            sys.stderr = previous_stderr


def _prompt_provider_secret(
    store: MemoryStore, model: str
) -> tuple[str, bytes] | Literal[False] | None:
    config = _provider_secret_config(model)
    if config is None:
        return None
    secret_name, _, label = config
    current = store.load_secret(secret_name)
    value = _ask(
        questionary.password(
            label,
            instruction="Leave blank to keep the saved key" if current else None,
        )
    ).strip()
    payload = value.encode() if value else current
    if not payload:
        print(f"{label} is required.")
        return False
    return secret_name, payload


def _load_provider_secret(store: MemoryStore, model: str) -> str | None:
    """Return the decrypted API key for ``model`` without exporting it to ``os.environ``."""
    config = _provider_secret_config(model)
    if config is None:
        return None
    secret_name, _, _ = config
    payload = store.load_secret(secret_name)
    return payload.decode() if payload else None


def _provider_secret_config(model: str) -> tuple[str, str, str] | None:
    return next(
        (config for prefix, config in PROVIDER_SECRETS.items() if model.startswith(prefix)),
        None,
    )


def _missing_provider_key_message(model: str) -> str:
    config = _provider_secret_config(model)
    if config is None:
        return (
            "The configured model provider API key is missing. "
            "Run `filo setup` on the computer that runs Filo."
        )
    _, env_name, label = config
    return f"{label} is missing. Run `filo setup` or set {env_name} on the computer that runs Filo."


class _DeferredProviderModel(Model):
    """Tier-2 API-key model deferred for background listeners until a key is configured.

    Avoids crash-looping under launchd/systemd/Task Scheduler when an API key is missing,
    reporting a clear ``SetupProblem`` per turn and recovering automatically once configured.
    """

    def __init__(self, store: MemoryStore, model_spec: str) -> None:
        super().__init__()
        self._store = store
        self._model_spec = model_spec
        self._message = _missing_provider_key_message(model_spec)
        prefix, _, name = model_spec.partition(":")
        self._system = prefix
        self._model_name = name
        self._resolved: Model | None = None
        self._lock = threading.Lock()

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def system(self) -> str:
        return self._system

    def _resolve(self) -> Model:
        with self._lock:
            if self._resolved is None:
                try:
                    resolved = _conversation_model(self._store, self._model_spec, check_login=True)
                except (UserError, ValueError) as error:
                    raise SetupProblem(self._message) from error
                if not isinstance(resolved, Model):
                    raise SetupProblem(self._message)
                self._resolved = resolved
            return self._resolved

    def prepare_request(
        self,
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
    ) -> tuple[ModelSettings | None, ModelRequestParameters]:
        resolved = self._resolve()
        merged = merge_model_settings(resolved.settings, model_settings)
        return resolved.prepare_request(merged, model_request_parameters)

    async def request(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
    ) -> ModelResponse:
        resolved = self._resolve()
        return await resolved.request(messages, model_settings, model_request_parameters)

    @asynccontextmanager
    async def request_stream(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
        run_context: RunContext[Any] | None = None,
    ) -> AsyncGenerator[StreamedResponse, None]:
        resolved = self._resolve()
        async with resolved.request_stream(
            messages, model_settings, model_request_parameters, run_context=run_context
        ) as stream:
            yield stream


def _conversation_model(store: MemoryStore, model: str, *, check_login: bool = True) -> str | Model:
    if model.startswith("codex:"):
        return codex_model(store, model.removeprefix("codex:"), check_login=check_login)
    if model.startswith(LOCAL_PREFIX):
        return _local_model(model.removeprefix(LOCAL_PREFIX))
    if model.startswith(OLLAMA_PREFIX):
        ollama_base_url = _ollama_base_url()
        os.environ.setdefault(OLLAMA_BASE_URL_ENV, ollama_base_url)
        return OllamaModel(
            model.removeprefix(OLLAMA_PREFIX),
            provider=OllamaProvider(base_url=ollama_base_url),
            settings=ModelSettings(max_tokens=MAX_REQUEST_OUTPUT_TOKENS),
        )
    api_key = _load_provider_secret(store, model)
    try:
        if model.startswith("openai:"):
            model_name = model.removeprefix("openai:")
            return OpenAIResponsesModel(
                model_name,
                provider=OpenAIProvider(api_key=api_key),
                settings=OpenAIResponsesModelSettings(
                    openai_store=False,
                    max_tokens=MAX_REQUEST_OUTPUT_TOKENS,
                ),
            )
        if model.startswith("anthropic:"):
            # PydanticAI otherwise asks for the model's whole maximum output, beyond the
            # context window's output reserve.
            return AnthropicModel(
                model.removeprefix("anthropic:"),
                provider=AnthropicProvider(api_key=api_key),
                settings=AnthropicModelSettings(max_tokens=MAX_REQUEST_OUTPUT_TOKENS),
            )
        if model.startswith("google:"):
            return GoogleModel(
                model.removeprefix("google:"),
                provider=GoogleProvider(api_key=api_key),
                settings=GoogleModelSettings(max_tokens=MAX_REQUEST_OUTPUT_TOKENS),
            )
        if model.startswith("openrouter:"):
            return OpenRouterModel(
                model.removeprefix("openrouter:"),
                provider=OpenRouterProvider(api_key=api_key),
                settings=OpenRouterModelSettings(max_tokens=MAX_REQUEST_OUTPUT_TOKENS),
            )
        if model.startswith("deepseek:"):
            return OpenAIChatModel(
                model.removeprefix("deepseek:"),
                provider=DeepSeekProvider(api_key=api_key),
                settings=OpenAIChatModelSettings(max_tokens=MAX_REQUEST_OUTPUT_TOKENS),
            )
    except UserError:
        if check_login:
            raise
        return _DeferredProviderModel(store, model)
    return model


def _sanitize_url_for_display(url: str) -> str:
    """Strip embedded URL credentials before displaying a URL in diagnostics or errors."""
    try:
        parsed = urlsplit(url)
    except ValueError:
        return re.sub(r"://[^/\s]*@", "://[REDACTED]@", url)
    if parsed.username is None and parsed.password is None and "@" not in parsed.netloc:
        return url
    host = parsed.hostname or ""
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    try:
        port = f":{parsed.port}" if parsed.port is not None else ""
    except ValueError:
        port = ""
    return parsed._replace(netloc=f"{host}{port}").geturl()


def _validated_http_url(url: str, *, env_name: str) -> str:
    safe_url = _sanitize_url_for_display(url)
    try:
        parsed = urlsplit(url)
    except ValueError as error:
        raise ValueError(
            f"{env_name} must use http:// or https:// with a host (got {safe_url!r})."
        ) from error
    if parsed.scheme.lower() not in {"http", "https"} or not parsed.hostname:
        raise ValueError(f"{env_name} must use http:// or https:// with a host (got {safe_url!r}).")
    if parsed.username is not None or parsed.password is not None or "@" in parsed.netloc:
        raise ValueError(
            f"{env_name} must not include embedded URL credentials (got {safe_url!r}); "
            "pass credentials through an API key environment variable instead."
        )
    return url


def _local_base_url() -> str:
    raw = os.getenv(LOCAL_BASE_URL_ENV, "").strip() or LOCAL_BASE_URL_DEFAULT
    return _validated_http_url(raw, env_name=LOCAL_BASE_URL_ENV)


def _ollama_base_url() -> str:
    raw = os.getenv(OLLAMA_BASE_URL_ENV, "").strip() or OLLAMA_BASE_URL_DEFAULT
    return _validated_http_url(raw, env_name=OLLAMA_BASE_URL_ENV)


def _is_loopback_host(hostname: str | None) -> bool:
    if not hostname:
        return False
    host = hostname.strip().lower().rstrip(".")
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _warn_cleartext_local_key(base_url: str, api_key: str) -> None:
    if not api_key:
        return
    parsed = urlsplit(base_url)
    if parsed.scheme.lower() == "http" and not _is_loopback_host(parsed.hostname):
        print(
            f"Warning: {LOCAL_API_KEY_ENV} is configured for non-loopback HTTP endpoint "
            f"{parsed.hostname}; the key will be sent in cleartext. Use https:// or a loopback "
            "address instead.",
            file=sys.stderr,
        )


def _endpoint_root(base_url: str) -> str:
    parsed = urlsplit(base_url)
    path = parsed.path.rstrip("/")
    if path.endswith("/v1"):
        path = path[:-3]
    return f"{parsed.scheme}://{parsed.netloc}{path}"


def _http_client(
    *,
    timeout: float = HTTP_PROBE_TIMEOUT_SECONDS,
    headers: dict[str, str] | None = None,
) -> httpx2.Client:
    return httpx2.Client(
        timeout=httpx2.Timeout(timeout, connect=timeout),
        headers=headers,
        follow_redirects=False,
    )


def _local_model(model_name: str) -> OpenAIChatModel:
    base_url = _local_base_url()
    raw_api_key = os.getenv(LOCAL_API_KEY_ENV, "").strip()
    _warn_cleartext_local_key(base_url, raw_api_key)
    settings = OpenAIChatModelSettings(max_tokens=MAX_REQUEST_OUTPUT_TOKENS)
    effort = os.getenv(LOCAL_REASONING_EFFORT_ENV, "").strip()
    if effort:
        settings["openai_reasoning_effort"] = cast(Any, effort)
    return OpenAIChatModel(
        model_name,
        provider=OpenAIProvider(
            base_url=base_url,
            api_key=raw_api_key or "local",
        ),
        settings=settings,
    )


def _provider_key_report(store: MemoryStore | None, model: str) -> str | None:
    config = _provider_secret_config(model)
    if config is None:
        return None
    secret_name, env_name, label = config
    if store is not None and store.load_secret(secret_name):
        return f"configured ({label}, encrypted store)"
    if os.getenv(env_name, "").strip():
        return f"configured ({label}, environment {env_name})"
    if model.startswith("google:") and os.getenv("GEMINI_API_KEY", "").strip():
        return f"configured ({label}, environment GEMINI_API_KEY)"
    return f"missing ({label}; run `filo setup` or set {env_name})"


def _permission_hygiene_report(data_dir: Path, *, platform: str = sys.platform) -> str:
    checks: list[str] = []
    for filename in ("memory.key", "filo.db"):
        path = data_dir / filename
        if not path.exists():
            checks.append(f"{filename} missing")
            continue
        owner_only = is_owner_only(path)
        if platform == "win32":
            if owner_only is True:
                checks.append(f"{filename} ok (Windows NTFS owner-only)")
            elif owner_only is False:
                checks.append(
                    f"{filename} too broad "
                    "(Windows ACL allows other principals or inherits permissions)"
                )
            else:
                checks.append(
                    f"{filename} unable to verify "
                    "(Windows ACL check failed or unsupported filesystem)"
                )
        else:
            try:
                mode: int | None = stat.S_IMODE(path.stat().st_mode)
            except OSError:
                mode = None
            if owner_only is True:
                detail = f"{mode:04o}" if mode is not None else "owner-only"
                checks.append(f"{filename} ok ({detail})")
            elif owner_only is False:
                detail = f"{mode:04o}; expected 0600" if mode is not None else "expected 0600"
                checks.append(f"{filename} too broad ({detail})")
            else:
                checks.append(f"{filename} unable to verify")
    return ", ".join(checks)


def _login_report(store: MemoryStore) -> str:
    credential = load_credential(store)
    if credential is None:
        return "not logged in"
    if credential.issued_after_rejection:
        # Such a token is not refreshed again after another 401.
        return "refreshed after a rejection; if replies fail, run `filo auth login`"
    expires = datetime.fromtimestamp(credential.expires_at).strftime("%Y-%m-%d %H:%M")
    if credential.expires_at <= datetime.now(UTC).timestamp():
        return f"access token expired at {expires}; it refreshes on the next request"
    return f"access token valid until {expires}; it refreshes automatically"


def _service_report() -> str:
    try:
        current = telegram_service.status()
    except (OSError, telegram_service.TelegramServiceError) as error:
        return f"unknown ({type(error).__name__})"
    if not current.installed:
        return "not installed; run `filo telegram` or `filo telegram-service install`"
    return "running" if current.running else "installed but not running"


def _error_errno(error: BaseException) -> int | None:
    current: BaseException | None = error
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        code = getattr(current, "errno", None)
        if isinstance(code, int):
            return code
        reason = getattr(current, "reason", None)
        if isinstance(reason, BaseException):
            current = reason
            continue
        current = current.__cause__ or current.__context__
    return None


def _local_endpoint_report() -> str:
    """Describe whether the configured `local:` server answers.

    A background service reaches this code path with a permission a terminal
    never lacks: macOS grants local network access to command-line tools and to
    launchd daemons, but not to launchd agents, which is how the Telegram
    listener is installed. The block surfaces as EHOSTUNREACH against an address
    that answers fine from a shell, so name it rather than leaving it to
    reappear later as an opaque model error.
    """
    try:
        base = _local_base_url()
    except ValueError as error:
        return f"invalid URL — {error}"
    display_base = _sanitize_url_for_display(base)
    raw_api_key = os.getenv(LOCAL_API_KEY_ENV, "").strip()
    _warn_cleartext_local_key(base, raw_api_key)
    headers = {"Authorization": f"Bearer {raw_api_key}"} if raw_api_key else None
    try:
        with _http_client(headers=headers) as client:
            response = client.get(f"{base.rstrip('/')}/models")
            response.raise_for_status()
            return f"{display_base} reachable"
    except (httpx2.HTTPError, OSError) as error:
        if _error_errno(error) == errno.EHOSTUNREACH:
            return (
                f"{display_base} unreachable — no route to host. A background service may "
                "lack macOS local network permission; see AGENTS.md."
            )
        return f"{display_base} unreachable — {type(error).__name__}"


def _ollama_endpoint_report() -> str:
    """Describe whether the configured `ollama:` server answers."""
    try:
        base = _ollama_base_url()
    except ValueError as error:
        return f"invalid URL — {error}"
    display_base = _sanitize_url_for_display(base)
    root = _endpoint_root(base)
    try:
        with _http_client() as client:
            response = client.get(f"{root}/api/tags")
            response.raise_for_status()
            return f"{display_base} reachable"
    except (httpx2.HTTPError, OSError) as error:
        if _error_errno(error) == errno.EHOSTUNREACH:
            return (
                f"{display_base} unreachable — no route to host. A background service may "
                "lack macOS local network permission; see AGENTS.md."
            )
        return f"{display_base} unreachable — {type(error).__name__}"


def _local_model_names() -> list[str]:
    try:
        base = _local_base_url()
    except ValueError:
        return []
    raw_api_key = os.getenv(LOCAL_API_KEY_ENV, "").strip()
    _warn_cleartext_local_key(base, raw_api_key)
    headers = {"Authorization": f"Bearer {raw_api_key}"} if raw_api_key else None
    try:
        with _http_client(headers=headers) as client:
            response = client.get(f"{base.rstrip('/')}/models")
            response.raise_for_status()
            payload = response.json()
    except (httpx2.HTTPError, OSError, ValueError, TypeError):
        return []
    if not isinstance(payload, dict):
        return []
    entries = payload.get("data")
    if not isinstance(entries, list):
        return []
    return [
        entry["id"]
        for entry in entries
        if isinstance(entry, dict) and isinstance(entry.get("id"), str) and entry["id"]
    ]


def _positive_int(value: object) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool) and value > 0:
        return value
    return None


def _model_context_window(model: str) -> int:
    detected: int | None = None
    if model.startswith(OLLAMA_PREFIX):
        detected = _ollama_context_window(model.removeprefix(OLLAMA_PREFIX))
    elif model.startswith(LOCAL_PREFIX):
        detected = _local_context_window(model.removeprefix(LOCAL_PREFIX))
    elif model.startswith("openrouter:"):
        detected = _openrouter_context_window(model.removeprefix("openrouter:"))
    else:
        detected = _lookup_cloud_context_window(model)
    if detected is not None and detected > 0:
        return min(detected, MAX_CONTEXT_WINDOW_TOKENS)
    return MAX_CONTEXT_WINDOW_TOKENS


def _lookup_cloud_context_window(model: str) -> int | None:
    provider_name: str | None = None
    model_name = model
    if ":" in model:
        prefix, _, rest = model.partition(":")
        model_name = rest
        provider_name = "openai" if prefix == "codex" else prefix
    if not model_name:
        return None
    try:
        found = lookup_context_window(model_name, provider_name=provider_name)
    except Exception:
        return None
    return _positive_int(found)


def _ollama_model_matches(candidate: object, target: str) -> bool:
    if not isinstance(candidate, str) or not candidate:
        return False
    if candidate == target:
        return True
    return candidate.removesuffix(":latest") == target.removesuffix(":latest")


def _parse_ollama_num_ctx(parameters: object) -> int | None:
    if isinstance(parameters, dict):
        return _positive_int(parameters.get("num_ctx"))
    if not isinstance(parameters, str):
        return None
    match = re.search(r"(?m)^\s*num_ctx\s+(\d+)\b", parameters)
    if match:
        return _positive_int(int(match.group(1)))
    return None


def _ollama_context_window(model: str) -> int | None:
    try:
        base_url = _ollama_base_url()
    except ValueError:
        return None
    root = _endpoint_root(base_url)
    with _http_client() as client:
        try:
            ps_response = client.get(f"{root}/api/ps")
            ps_response.raise_for_status()
            ps_payload = ps_response.json()
        except (httpx2.HTTPError, OSError, ValueError, TypeError):
            ps_payload = None
        if isinstance(ps_payload, dict) and isinstance(ps_payload.get("models"), list):
            for entry in ps_payload["models"]:
                if not isinstance(entry, dict):
                    continue
                if _ollama_model_matches(entry.get("name"), model) or _ollama_model_matches(
                    entry.get("model"), model
                ):
                    length = _positive_int(entry.get("context_length"))
                    if length is not None:
                        return length
        try:
            show_response = client.post(f"{root}/api/show", json={"model": model})
            show_response.raise_for_status()
            show_payload = show_response.json()
        except (httpx2.HTTPError, OSError, ValueError, TypeError):
            return None
    if not isinstance(show_payload, dict):
        return None
    num_ctx = _parse_ollama_num_ctx(show_payload.get("parameters"))
    if num_ctx is not None:
        return num_ctx
    model_info = show_payload.get("model_info")
    if not isinstance(model_info, dict):
        return None
    values = [
        length
        for key, value in model_info.items()
        if key.endswith(".context_length") and (length := _positive_int(value)) is not None
    ]
    return max(values) if values else None


def _local_context_window(model: str) -> int | None:
    try:
        base_url = _local_base_url()
    except ValueError:
        return None
    raw_api_key = os.getenv(LOCAL_API_KEY_ENV, "").strip()
    _warn_cleartext_local_key(base_url, raw_api_key)
    headers = {"Authorization": f"Bearer {raw_api_key}"} if raw_api_key else None
    root = _endpoint_root(base_url)
    with _http_client(headers=headers) as client:
        # llama.cpp: GET /props -> default_generation_settings.n_ctx
        try:
            response = client.get(f"{root}/props")
            response.raise_for_status()
            payload = response.json()
            if isinstance(payload, dict):
                settings = payload.get("default_generation_settings")
                if isinstance(settings, dict):
                    n_ctx = _positive_int(settings.get("n_ctx"))
                    if n_ctx is not None:
                        return n_ctx
        except (httpx2.HTTPError, OSError, ValueError, TypeError):
            pass
        # LM Studio: GET /api/v0/models -> loaded_context_length over max_context_length
        try:
            response = client.get(f"{root}/api/v0/models")
            response.raise_for_status()
            payload = response.json()
            if isinstance(payload, dict) and isinstance(payload.get("data"), list):
                for entry in payload["data"]:
                    if not isinstance(entry, dict) or entry.get("id") != model:
                        continue
                    loaded = _positive_int(entry.get("loaded_context_length"))
                    if loaded is not None:
                        return loaded
                    maximum = _positive_int(entry.get("max_context_length"))
                    if maximum is not None:
                        return maximum
        except (httpx2.HTTPError, OSError, ValueError, TypeError):
            pass
        # vLLM / OpenAI-compatible: GET /v1/models -> max_model_len
        try:
            response = client.get(f"{base_url.rstrip('/')}/models")
            response.raise_for_status()
            payload = response.json()
            if isinstance(payload, dict) and isinstance(payload.get("data"), list):
                for entry in payload["data"]:
                    if not isinstance(entry, dict) or entry.get("id") != model:
                        continue
                    max_len = _positive_int(entry.get("max_model_len"))
                    if max_len is not None:
                        return max_len
        except (httpx2.HTTPError, OSError, ValueError, TypeError):
            pass
    return None


def _openrouter_context_window(model: str) -> int | None:
    try:
        found = lookup_context_window(model, provider_name="openrouter")
    except Exception:
        found = None
    if (length := _positive_int(found)) is not None:
        return length
    try:
        with _http_client() as client:
            response = client.get(OPENROUTER_MODELS_URL)
            response.raise_for_status()
            payload = response.json()
    except (httpx2.HTTPError, OSError, ValueError, TypeError):
        return None
    if not isinstance(payload, dict) or not isinstance(payload.get("data"), list):
        return None
    for entry in payload["data"]:
        if isinstance(entry, dict) and entry.get("id") == model:
            length = _positive_int(entry.get("context_length"))
            if length is not None:
                return length
    return None


def _pair_telegram_user(token: str) -> tuple[int, int]:
    with TelegramBot(token) as bot:
        identity = bot.get_me()
        username = identity.get("username")
        if not isinstance(username, str) or not username:
            raise TelegramError("Telegram returned a bot without a username.")
        bot.delete_webhook()
        pending = bot.get_updates(-1, timeout=0)
        offset = (
            max(
                (
                    update["update_id"]
                    for update in pending
                    if isinstance(update.get("update_id"), int)
                ),
                default=-1,
            )
            + 1
        )
        code = secrets.token_urlsafe(6)
        print(f"Open https://t.me/{username}?start={code} and press Start.")
        print("Waiting for your private Telegram message (Ctrl-C to cancel)...")

        while True:
            for update in bot.get_updates(offset or None):
                update_id = update.get("update_id")
                if not isinstance(update_id, int):
                    continue
                offset = update_id + 1
                message = update.get("message")
                if not isinstance(message, dict) or message.get("text") != f"/start {code}":
                    continue
                sender = message.get("from")
                chat = message.get("chat")
                if (
                    not isinstance(sender, dict)
                    or not isinstance(chat, dict)
                    or chat.get("type") != "private"
                    or sender.get("is_bot") is True
                    or not isinstance(sender.get("id"), int)
                ):
                    continue
                label = sender.get("username") or sender.get("first_name") or sender["id"]
                confirmed = _ask(_yes_no_select(f"Connect Telegram account {label}?", default=True))
                if confirmed:
                    return sender["id"], offset


def _ask(question: questionary.Question):
    answer = question.ask()
    if answer is None:
        raise KeyboardInterrupt
    return answer


def _yes_no_select(message: str, *, default: bool) -> questionary.Question:
    choices = [
        questionary.Choice("Yes", value=True),
        questionary.Choice("No", value=False),
    ]
    return questionary.select(
        message,
        choices=choices,
        default=choices[0 if default else 1],
    )


def _telegram_config(store: MemoryStore) -> bool:
    state = store.load_app_state()
    return bool(store.load_secret(TELEGRAM_SECRET) and state.telegram_allowed_user_id)


def _auth(args: argparse.Namespace, store: MemoryStore) -> int:
    try:
        if args.auth_command == "login":
            credential = login_codex(store)
            print(f"Logged in with ChatGPT Codex account {credential.account_id}.")
        elif args.auth_command == "status":
            credential = load_credential(store)
            if credential is None:
                print("Not logged in.")
                return 1
            expires = datetime.fromtimestamp(credential.expires_at, UTC).isoformat()
            print(f"Logged in with ChatGPT Codex account {credential.account_id}.")
            print(
                f"Access token expires: {expires}. Running chats and the Telegram listener "
                "refresh it automatically before expiry or after a rejected request."
            )
        elif args.auth_command == "logout":
            logout_codex(store)
            print("ChatGPT Codex credentials deleted.")
    except AuthError as error:
        print(f"Authentication error: {error}")
        return 2
    return 0


def _prepare_semantic_memory() -> bool:
    print("Preparing local semantic memory (the model downloads on first setup)...")
    try:
        _verify_embedding_inference(_default_embedder(local_files_only=False))
    except Exception as error:
        print(f"Semantic memory setup failed: {type(error).__name__}: {error}")
        return False
    print("Local semantic memory is ready.")
    return True


def _embedding_cache_info():
    try:
        cache = scan_cache_dir()
    except CacheNotFound:
        return None, None, []
    model = next(
        (
            repo
            for repo in cache.repos
            if repo.repo_type == "model" and repo.repo_id == DEFAULT_EMBEDDING_REPO
        ),
        None,
    )
    model_path = str(model.repo_path) if model else DEFAULT_EMBEDDING_REPO.replace("/", "--")
    warnings = [warning for warning in cache.warnings if model_path in str(warning)]
    return cache, model, warnings


def _embedding_revision(model):
    return (
        next(
            (
                revision
                for revision in model.revisions
                if revision.commit_hash == DEFAULT_EMBEDDING_REVISION
            ),
            None,
        )
        if model
        else None
    )


def _default_embedder(*, local_files_only: bool) -> Embedder:
    snapshot = snapshot_download(
        DEFAULT_EMBEDDING_REPO,
        revision=DEFAULT_EMBEDDING_REVISION,
        local_files_only=local_files_only,
    )
    return Embedder(f"sentence-transformers:{snapshot}")


class _LocalEmbeddingModel(EmbeddingModel):
    """The local embedding model, resolved on first use and again after every failure.

    Until setup is complete each use fails closed with the fix, so a running listener recovers
    as soon as the model is installed, without a restart.
    """

    def __init__(self, store: MemoryStore) -> None:
        super().__init__()
        self._store = store
        self._model: EmbeddingModel | None = None
        self._lock = threading.Lock()

    @property
    def model_name(self) -> str:
        return DEFAULT_EMBEDDING_MODEL

    @property
    def system(self) -> str:
        return "sentence-transformers"

    async def embed(
        self,
        inputs: str | Sequence[str],
        *,
        input_type: EmbedInputType,
        settings: EmbeddingSettings | None = None,
    ) -> EmbeddingResult:
        return await self._resolve().embed(inputs, input_type=input_type, settings=settings)

    def _resolve(self) -> EmbeddingModel:
        with self._lock:
            if self._model is None:
                if self._store.load_app_state().embedding_model != DEFAULT_EMBEDDING_MODEL:
                    raise SetupProblem(
                        "Semantic memory is not configured. "
                        "Run `filo setup` on the computer that runs Filo."
                    )
                try:
                    model = _default_embedder(local_files_only=True).model
                    # Embedder defers resolving a model given by name, so its `.model` is
                    # still that name until first use.
                    if isinstance(model, str):
                        model = infer_embedding_model(model)
                except Exception as error:
                    raise SetupProblem(
                        "Semantic memory is unavailable. "
                        "Run `filo memory model install` on the computer that runs Filo."
                    ) from error
                self._model = model
            return self._model


def _verify_embedding_inference(embedder: Embedder) -> int:
    document = embedder.embed_documents_sync(
        ["I often postpone difficult phone calls."]
    ).embeddings[0]
    query = embedder.embed_query_sync("I avoid difficult calls").embeddings[0]
    if not document or len(document) != len(query):
        raise RuntimeError("embedding dimensions do not match")
    return len(document)


def _format_size(size: int) -> str:
    value = float(size)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if value < 1024 or unit == "TiB":
            return f"{value:.1f} {unit}"
        value /= 1024
    raise AssertionError("unreachable")


def _print_embedding_model_status() -> bool:
    _, model, warnings = _embedding_cache_info()
    print(f"Model: {DEFAULT_EMBEDDING_MODEL}")
    if warnings:
        print("Status: corrupted")
        for warning in warnings:
            print(f"Warning: {warning}")
        return False
    revision = _embedding_revision(model)
    if revision is None:
        print("Status: not installed")
        print(f"Required revision: {DEFAULT_EMBEDDING_REVISION}")
        return False
    print("Status: installed")
    print(f"Location: {model.repo_path}")
    print(f"Size: {_format_size(revision.size_on_disk)}")
    print(f"Revision: {revision.commit_hash}")
    return True


def _memory_model(args: argparse.Namespace) -> int:
    if args.model_command == "status":
        return 0 if _print_embedding_model_status() else 1
    if args.model_command == "install":
        if not _prepare_semantic_memory():
            return 2
        if (args.data_dir / "filo.db").exists():
            store = MemoryStore(args.data_dir)
            state = store.load_app_state()
            state.embedding_model = DEFAULT_EMBEDDING_MODEL
            store.save_app_state(state)
            print("Semantic memory configuration updated.")
        _print_embedding_model_status()
        return 0

    cache, model, warnings = _embedding_cache_info()
    if warnings:
        _print_embedding_model_status()
        return 2
    revision = _embedding_revision(model)
    if cache is None or revision is None:
        print("Embedding model is not installed.")
        return 1 if args.model_command == "verify" else 0

    if args.model_command == "verify":
        try:
            result = HfApi().verify_repo_checksums(
                DEFAULT_EMBEDDING_REPO,
                revision=DEFAULT_EMBEDDING_REVISION,
                token=False,
            )
            if result.mismatches:
                raise RuntimeError(f"{len(result.mismatches)} checksum mismatch(es)")
            dimensions = _verify_embedding_inference(
                Embedder(f"sentence-transformers:{revision.snapshot_path}")
            )
        except Exception as error:
            print(f"Embedding model verification failed: {type(error).__name__}: {error}")
            return 2
        print(
            f"Embedding model verified: {result.checked_count} files, "
            f"{dimensions} dimensions, local inference OK."
        )
        return 0

    strategy = cache.delete_revisions(DEFAULT_EMBEDDING_REVISION)
    confirmed = (
        args.yes
        or input(
            f"Delete only {DEFAULT_EMBEDDING_REPO} from the shared Hugging Face cache "
            f"and free {strategy.expected_freed_size_str}? [y/N] "
        )
        .strip()
        .lower()
        == "y"
    )
    if not confirmed:
        print("Cancelled.")
        return 1
    strategy.execute()
    print(
        f"Embedding model removed; freed {strategy.expected_freed_size_str}. "
        "Encrypted memory data was not changed."
    )
    return 0


def _memory(args: argparse.Namespace, store: MemoryStore) -> int:
    try:
        if args.memory_command == "show":
            print(
                _json(
                    [
                        item.model_dump(mode="json")
                        for item in store.list_claims(include_inactive=True)
                    ]
                )
            )
        elif args.memory_command == "case":
            print(store.load_formulation().model_dump_json(indent=2))
        elif args.memory_command == "sessions":
            print(_json([session.model_dump() for session in store.list_sessions()]))
        elif args.memory_command == "interventions":
            print(_json([item.model_dump(mode="json") for item in store.list_interventions()]))
        elif args.memory_command == "review":
            reviewed, _ = store.review_hypotheses(
                [
                    HypothesisReview(
                        memory_id=args.id,
                        fit=ClaimFit(args.fit),
                        evidence_quote=args.evidence,
                    )
                ],
                0,
                args.evidence,
            )
            print(reviewed[0].model_dump_json(indent=2))
        elif args.memory_command == "correct":
            print(
                store.correct_claim(
                    ClaimCorrection(
                        memory_id=args.id,
                        correction_quote=args.text,
                        replacement_quote=args.text,
                    ),
                    0,
                    args.text,
                ).model_dump_json(indent=2)
            )
        elif args.memory_command == "recap":
            print(render_recap(build_recap(store, args.weeks)))
        elif args.memory_command == "wellbeing":
            locale = store.load_app_state().default_locale or "en-US"
            print("\n".join(trend_lines(store.list_wellbeing_checks(), locale)))
        elif args.memory_command == "forget" and args.id.startswith("wb_"):
            if not store.forget_wellbeing_check(args.id):
                print("Wellbeing check not found.")
                return 1
            print(f"Wellbeing check {args.id} deleted.")
        elif args.memory_command == "forget":
            print(store.forget_claim(args.id).model_dump_json(indent=2))
    except (KeyError, ValueError) as error:
        print(str(error))
        return 2
    return 0


def _chat(session: ChatSession, store: MemoryStore) -> int:
    if not _ensure_chat_consent(store, session.locale):
        return 1

    print("Commands: /case, /memory [page], /sessions [page|id], /interventions [page],")
    print("          /correct <id> <text>,")
    print("          /forget <id>, /recap [weeks], /wellbeing, /retry, /crisis, /end, /help,")
    print("          /quit")
    while True:
        try:
            user_text = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not user_text:
            continue
        if user_text == "/quit":
            return 0
        if user_text == "/retry":
            if session.failed_text is None:
                print("Nothing to retry.")
                continue
            user_text = session.failed_text
            print(f"you> {user_text}")
        elif user_text.startswith("/"):
            if _chat_command(user_text, session, store):
                continue
            print("Unknown command. Use /help.")
            continue
        console = Console()
        live = (
            Live(
                "",
                console=console,
                auto_refresh=False,
                transient=True,
                redirect_stdout=False,
                redirect_stderr=False,
            )
            if console.is_terminal
            else None
        )

        def render(
            event: TurnStreamEvent,
            live_display: Live | None = live,
        ) -> None:
            if event.kind is not TurnStreamKind.REPLY:
                (live_display.console.print if live_display else print)(event.text)
                return
            if live_display:
                live_display.update(f"filo> {event.text}", refresh=True)

        if live:
            live.start()
        failure: Exception | None = None
        try:
            turn = session.respond(user_text, on_event=render)
        except Exception as error:  # Provider SDKs expose different error types.
            failure = error
        finally:
            if live:
                live.stop()
        if failure is not None:
            print(_report_failure(failure, session, store))
            continue
        print(f"filo> {turn.text}")
        if turn.notice:
            print(f"notice> {turn.notice}")


def _session_model_name(session: ChatSession, store: MemoryStore) -> str | None:
    configured = getattr(session, "configured_model", None)
    if isinstance(configured, str) and configured.strip():
        return configured.strip()
    model = getattr(session, "model", None)
    if isinstance(model, str) and model.strip():
        return model.strip()
    state_model: str | None = None
    with suppress(Exception):
        state_model = store.load_app_state().default_model
    if model is not None:
        system = getattr(model, "system", None)
        name = getattr(model, "model_name", None)
        if system not in {"function", "test"} and not (
            isinstance(name, str) and name.startswith("function:")
        ):
            if (
                isinstance(state_model, str)
                and state_model.startswith(LOCAL_PREFIX)
                and (not isinstance(name, str) or state_model == f"{LOCAL_PREFIX}{name}")
            ):
                return state_model
            if isinstance(name, str) and name:
                prefix, sep, _rest = name.partition(":")
                if sep and prefix.strip().lower() in _PROVIDER_ALIASES:
                    return name
                if isinstance(system, str) and system:
                    return f"{system}:{name}"
    if isinstance(state_model, str) and state_model.strip():
        return state_model.strip()
    return None


def _report_failure(error: Exception, session: ChatSession, store: MemoryStore) -> str:
    """Record a failed turn's kind for `filo doctor` and return the notice to show."""
    locale = getattr(session, "locale", "en-US") or "en-US"
    model_name = _session_model_name(session, store)
    failure = classify(error, model=model_name, locale=locale)
    # Ephemeral mode writes nothing about the conversation to disk.
    if getattr(session, "memory_mode", None) is not MemoryMode.EPHEMERAL:
        with suppress(Exception):  # A busy store must not hide the notice.
            store.record_failure(failure.kind.value, failure.error_class)
    return failure.notice(locale=locale)


def _chat_tui(
    session: ChatSession,
    store: MemoryStore,
    conversation_store: MemoryStore | None = None,
) -> int:
    if not _ensure_chat_consent(store, session.locale):
        return 1
    from filo.tui import FiloApp

    active_store = conversation_store or getattr(session, "memory", None) or store
    app = FiloApp(
        session,
        active_store,
        lambda command, output: _chat_command(
            command,
            session,
            store,
            output=output,
        ),
        lambda error: _report_failure(error, session, store),
        settings_store=store,
    )
    app.run()
    return 0


def _uses_tui(args: argparse.Namespace) -> bool:
    return not args.plain and sys.stdin.isatty() and sys.stdout.isatty()


def _ensure_chat_consent(store: MemoryStore, locale: str = "en-US") -> bool:
    state = store.load_app_state()
    consent = "I UNDERSTAND"
    if state.consent_version != "alpha-4":
        notice = (
            "Filo is experimental AI for adults using it privately for self-reflection. "
            "It is not therapy, diagnosis, medical advice, emergency care, or human monitoring, "
            "and its output can be wrong. A remote model provider receives messages, successful "
            "session history, a separate bounded case-data envelope, and any dynamically loaded "
            "skill when configured. Embeddings run locally. The current memory mode is "
            f"{state.default_memory_mode.value}; local retention is configurable and does not "
            "control provider, Telegram, export, backup, or terminal copies. "
            "Exports are plaintext. "
            "By continuing, you confirm that you are at least 18 and accept these data flows."
        )
        print(notice)
        # Emergency resources never wait behind consent, as in Telegram.
        print(crisis_resources(locale))
        if input(f"Type {consent} to continue: ").strip() != consent:
            print("Consent not recorded.")
            return False
        state.consent_version = "alpha-4"
        store.save_app_state(state)
    return True


class _StoreView(TelegramChannel):
    """Minimal adapter binding only ``store`` to reuse TelegramChannel's clean formatters."""

    def __init__(self, store: MemoryStore) -> None:
        self.store = store


def _chat_command(
    command: str,
    session: ChatSession,
    store: MemoryStore,
    *,
    output: Callable[[str], None] = print,
) -> bool:
    parts = command.split(maxsplit=2)
    name = parts[0]
    argument = command.partition(" ")[2].strip() or None
    memory = getattr(session, "memory", None) or store
    view = _StoreView(memory)
    try:
        if name == "/help":
            output("/case /memory [page] /sessions [page|id] /correct <id> <text>")
            output(
                "/interventions [page] /forget <id> /recap [weeks] /wellbeing "
                "/retry /crisis /end /quit"
            )
        elif name == "/crisis":
            output(crisis_resources(session.locale))
        elif name == "/case":
            output(view._case())
        elif name == "/memory":
            output(view._memory(argument))
        elif name == "/sessions":
            output(view._sessions(argument))
        elif name == "/interventions":
            output(view._interventions(argument))
        elif name == "/correct" and len(parts) == 3:
            output(
                memory.correct_claim(
                    ClaimCorrection(
                        memory_id=parts[1],
                        correction_quote=parts[2],
                        replacement_quote=parts[2],
                    ),
                    0,
                    parts[2],
                ).model_dump_json(indent=2)
            )
        elif name == "/recap":
            weeks = int(parts[1]) if len(parts) > 1 else DEFAULT_RECAP_WEEKS
            output(render_recap(build_recap(memory, weeks)))
        elif name == "/wellbeing":
            output(
                wellbeing_command(
                    command.partition(" ")[2],
                    checks=memory,
                    settings=store,
                    locale=session.locale,
                    can_record=session.memory_mode is not MemoryMode.TRANSCRIPT_ONLY,
                )
            )
        elif name == "/forget" and len(parts) >= 2 and parts[1].startswith("wb_"):
            found = memory.forget_wellbeing_check(parts[1])
            output("Wellbeing check deleted." if found else "Wellbeing check not found.")
        elif name == "/forget" and len(parts) >= 2:
            output(memory.forget_claim(parts[1]).model_dump_json(indent=2))
        elif name == "/end":
            closed = session.end()
            message = (
                "No active session." if closed is None else "Session closed; transcript preserved."
            )
            output(message)
            # Closing a session is a calm moment for the optional wellbeing check. A mode that
            # keeps no checks neither offers one nor records that it did.
            if session.memory_mode is MemoryMode.STANDARD:
                offer = wellbeing_offer(checks=memory, settings=store, locale=session.locale)
                if offer:
                    output(offer)
        else:
            return False
    except (KeyError, ValueError) as error:
        output(str(error))
    return True


def _json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2)


def _context_window_tokens(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("Context window must be an integer.") from error
    if not MIN_CONTEXT_WINDOW_TOKENS <= parsed <= MAX_CONTEXT_WINDOW_TOKENS:
        raise argparse.ArgumentTypeError(
            f"Context window must be between {MIN_CONTEXT_WINDOW_TOKENS} "
            f"and {MAX_CONTEXT_WINDOW_TOKENS} tokens."
        )
    return parsed


def _memory_mode_arg(value: str) -> MemoryMode:
    try:
        return MemoryMode(value.replace("-", "_"))
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "Memory mode must be standard, transcript-only, or ephemeral."
        ) from error


def _optional_days(value: str) -> int | None:
    if value.casefold() in {"none", "off"}:
        return None
    try:
        parsed = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "Retention days must be a positive integer or 'none'."
        ) from error
    if parsed < 1:
        raise argparse.ArgumentTypeError("Retention days must be positive.")
    return parsed


def _retention(args: argparse.Namespace, store: MemoryStore) -> int:
    state = store.load_app_state()
    if args.retention_command == "show":
        print(state.retention_policy.model_dump_json(indent=2))
        return 0
    if args.retention_command == "set":
        state.retention_policy = RetentionPolicy(
            raw_message_days=args.raw_message_days,
            session_summary_days=args.session_summary_days,
            stale_hypothesis_days=args.stale_hypothesis_days,
        )
        store.save_app_state(state)
        print(state.retention_policy.model_dump_json(indent=2))
        return 0
    result = store.apply_retention(
        state.retention_policy,
        dry_run=args.retention_command == "dry-run",
    )
    label = "Would remove" if args.retention_command == "dry-run" else "Removed"
    print(
        f"{label}: {result['messages']} messages, "
        f"{result['wellbeing_checks']} wellbeing checks, "
        f"{result['session_summaries']} session summaries, "
        f"{result['stale_hypotheses']} stale hypotheses."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
