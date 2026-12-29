"""Experimental ChatGPT OAuth for the Codex subscription backend."""

from __future__ import annotations

import asyncio
import atexit
import base64
import contextlib
import json
import math
import re
import threading
import time
import webbrowser
from collections.abc import Awaitable, Callable
from importlib.metadata import PackageNotFoundError, version
from typing import Any

import httpx2
from openai import OpenAIError
from pydantic import BaseModel, Field
from pydantic_ai.models.openai import OpenAIResponsesModelSettings
from pydantic_ai.models.openai_codex import OpenAICodexModel
from pydantic_ai.providers.openai_codex import (
    OpenAICodexCredentials,
    OpenAICodexCredentialSource,
    OpenAICodexProvider,
)

from filo.memory import MemoryStore
from filo.process_lock import exclusive_lock

CLIENT_ID = "app_EMoamEEZ73f0CkXaXp7hrann"
AUTH_BASE_URL = "https://auth.openai.com"
DEVICE_USER_CODE_URL = f"{AUTH_BASE_URL}/api/accounts/deviceauth/usercode"
DEVICE_TOKEN_URL = f"{AUTH_BASE_URL}/api/accounts/deviceauth/token"
TOKEN_URL = f"{AUTH_BASE_URL}/oauth/token"
DEVICE_REDIRECT_URI = f"{AUTH_BASE_URL}/deviceauth/callback"
DEVICE_VERIFICATION_URI = f"{AUTH_BASE_URL}/codex/device"
JWT_CLAIM = "https://api.openai.com/auth"
SECRET_NAME = "openai-codex"
LOCK_NAME = "codex-auth.lock"
REFRESH_MARGIN_SECONDS = 60
AUTH_TIMEOUT = httpx2.Timeout(30.0, connect=10.0, read=20.0, write=10.0, pool=10.0)
_ERROR_CODE_RE = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")
_CLIENT_LOCK = threading.Lock()
_DEFAULT_CLIENT: httpx2.Client | None = None


def _user_agent() -> str:
    try:
        return f"filo-cli/{version('filo-cli')}"
    except PackageNotFoundError:
        return "filo-cli/0"


def _auth_client(*, transport: httpx2.BaseTransport | None = None) -> httpx2.Client:
    return httpx2.Client(
        timeout=AUTH_TIMEOUT,
        headers={"User-Agent": _user_agent()},
        transport=transport,
    )


def _default_client() -> httpx2.Client:
    global _DEFAULT_CLIENT
    with _CLIENT_LOCK:
        if _DEFAULT_CLIENT is None or _DEFAULT_CLIENT.is_closed:
            _DEFAULT_CLIENT = _auth_client()
        return _DEFAULT_CLIENT


def close_auth_client() -> None:
    """Close the shared synchronous OAuth HTTP client if one was opened."""
    global _DEFAULT_CLIENT
    with _CLIENT_LOCK:
        client = _DEFAULT_CLIENT
        _DEFAULT_CLIENT = None
    if client is not None and not client.is_closed:
        client.close()


atexit.register(close_auth_client)


class CodexCredential(BaseModel):
    access_token: str = Field(repr=False)
    refresh_token: str = Field(repr=False)
    expires_at: int
    account_id: str
    # Stored with the credential so every process honors it: a token obtained
    # because of a 401 is never refreshed again after another 401.
    issued_after_rejection: bool = False


class AuthError(RuntimeError, OpenAIError):
    """A ChatGPT login or token failure. As an `OpenAIError`, the SDK raises it unchanged from a
    request instead of retrying it and reporting a connection failure."""


class LoginRequired(AuthError):
    """No usable ChatGPT login: the user has to run `filo auth login`."""


class _HTTPError(AuthError):
    def __init__(self, status: int, body: str = "") -> None:
        # The body stays out of the message and off the instance: a token endpoint response
        # must never reach a log or traceback through an exception string or attribute.
        code = _error_code(body)
        super().__init__(
            f"OpenAI authentication failed (HTTP {status}"
            + (f", {code})" if code else ")")
            + ". Run `filo auth login` if this persists."
        )
        self.status = status
        self.code = code


def login_codex(
    store: MemoryStore,
    *,
    notify: Callable[[str], None] = print,
    open_browser: Callable[[str], object] = webbrowser.open,
    sleep: Callable[[float], None] = time.sleep,
    monotonic: Callable[[], float] = time.monotonic,
    transport: httpx2.BaseTransport | None = None,
) -> CodexCredential:
    with _auth_client(transport=transport) as client:
        device = _request_json(DEVICE_USER_CODE_URL, {"client_id": CLIENT_ID}, client=client)
        device_id = _required_str(device, "device_auth_id")
        user_code = _required_str(device, "user_code")
        interval_value = device.get("interval", 5)
        if isinstance(interval_value, str):
            try:
                interval_value = int(interval_value.strip(), 10)
            except ValueError as error:
                raise AuthError(
                    "OpenAI authentication response contains an invalid interval."
                ) from error
        if (
            not isinstance(interval_value, int | float)
            or isinstance(interval_value, bool)
            or not math.isfinite(interval_value)
            or interval_value <= 0
        ):
            raise AuthError("OpenAI authentication response contains an invalid interval.")
        interval = max(1.0, float(interval_value))
        notify(f"Open {DEVICE_VERIFICATION_URI} and enter code: {user_code}")
        open_browser(DEVICE_VERIFICATION_URI)

        deadline = monotonic() + 15 * 60
        while monotonic() < deadline:
            sleep(interval)
            try:
                result = _request_json(
                    DEVICE_TOKEN_URL,
                    {"device_auth_id": device_id, "user_code": user_code},
                    client=client,
                )
            except _HTTPError as error:
                code = error.code
                if error.status in {403, 404} or code == "deviceauth_authorization_pending":
                    continue
                if code == "slow_down":
                    interval += 5
                    continue
                raise
            credential = _exchange_code(
                _required_str(result, "authorization_code"),
                _required_str(result, "code_verifier"),
                client=client,
            )
            # A running listener may be refreshing the previous login; writing
            # under its lock keeps that refresh from overwriting this one.
            with credential_lock(store):
                save_credential(store, credential)
            return credential
    raise AuthError("ChatGPT login timed out after 15 minutes.")


def load_credential(store: MemoryStore) -> CodexCredential | None:
    payload = store.load_secret(SECRET_NAME)
    return None if payload is None else CodexCredential.model_validate_json(payload)


def save_credential(store: MemoryStore, credential: CodexCredential) -> None:
    store.save_secret(SECRET_NAME, credential.model_dump_json().encode())


def logout_codex(store: MemoryStore) -> None:
    with credential_lock(store):
        store.delete_secret(SECRET_NAME)


def credential_lock(store: MemoryStore) -> contextlib.AbstractContextManager[None]:
    """Serialize a credential change with any refresh in another process."""
    return exclusive_lock(store.directory / LOCK_NAME)


class CodexTokenSource(OpenAICodexCredentialSource):
    """Hand out a current access token, refreshing it at most once across processes.

    The refresh token rotates on every use, so the Telegram listener and an
    interactive chat must not both spend it. Refreshes run under an exclusive
    lock file next to the encrypted store, and the store is re-read after the
    lock is acquired so a process that waited reuses the other one's result.
    """

    def __init__(
        self,
        store: MemoryStore,
        *,
        clock: Callable[[], float] = time.time,
        refresh: Callable[[str], CodexCredential] | None = None,
        transport: httpx2.BaseTransport | None = None,
    ) -> None:
        self._store = store
        self._clock = clock
        self._refresh = (
            refresh
            if refresh is not None
            else (
                (lambda token: _refresh(token, transport=transport))
                if transport is not None
                else _refresh
            )
        )
        self._lock_path = store.directory / LOCK_NAME
        self._thread_lock = threading.Lock()

    def current(self) -> CodexCredential:
        # Read the store on every request so a logout or a new login made by
        # another process takes effect on the next turn.
        stored = load_credential(self._store)
        if stored is None:
            raise LoginRequired("Not logged in. Run `filo auth login` first.")
        if not self._expiring(stored):
            return stored
        return self._refreshed(stored)

    def after_rejection(self, rejected: CodexCredential) -> CodexCredential | None:
        """Return a different credential after a 401, or None when retrying cannot help.

        A token that was itself obtained because of a 401 and is rejected again
        points at a problem a refresh does not fix, so it is not refreshed again:
        each refresh rotates the refresh token.
        """
        if rejected.issued_after_rejection:
            return None
        return self._refreshed(rejected, after_rejection=True)

    def _expiring(self, credential: CodexCredential) -> bool:
        return credential.expires_at <= self._clock() + REFRESH_MARGIN_SECONDS

    def _refreshed(
        self, stale: CodexCredential, *, after_rejection: bool = False
    ) -> CodexCredential:
        with self._thread_lock, exclusive_lock(self._lock_path):
            stored = load_credential(self._store)
            if stored is None:
                raise LoginRequired("Not logged in. Run `filo auth login` first.")
            if stored != stale and not self._expiring(stored):
                return stored
            credential = self._refresh(stored.refresh_token)
            if after_rejection:
                credential = credential.model_copy(update={"issued_after_rejection": True})
            save_credential(self._store, credential)
            return credential

    async def load(self) -> OpenAICodexCredentials:
        return _provider_credentials(await asyncio.to_thread(self.current))

    async def save(self, credentials: OpenAICodexCredentials) -> None:
        # `FiloCodexProvider` refreshes through `current()` and never calls this. If an upgrade
        # bypassed that hook, the provider's own refresh still persists the rotated tokens
        # under the same lock instead of losing the login.
        credential = CodexCredential(
            access_token=credentials.access_token,
            refresh_token=credentials.refresh_token,
            expires_at=_expires_at(credentials.access_token),
            account_id=credentials.account_id,
        )

        def persist() -> None:
            with credential_lock(self._store):
                save_credential(self._store, credential)

        await asyncio.to_thread(persist)


class FiloCodexProvider(OpenAICodexProvider):
    """PydanticAI's Codex provider with Filo's token source behind every request.

    The built-in provider keeps credentials in memory and refreshes without an inter-process
    lock. Filo instead reads the encrypted store per request, so a logout or a new login reaches
    running processes, refreshes under `codex-auth.lock`, and never refreshes a token that was
    itself issued after a 401 when it is rejected again.
    """

    def __init__(self, tokens: CodexTokenSource, *, http_client: httpx2.AsyncClient) -> None:
        super().__init__(credential_source=tokens, http_client=http_client)
        self._tokens = tokens

    async def _prepare_request_credentials(
        self,
    ) -> tuple[OpenAICodexCredentials, Callable[[], Awaitable[OpenAICodexCredentials]]]:
        # Store reads, lock waits, and refreshes block, so they run in a worker
        # thread instead of stalling the event loop that streams the reply.
        credential = await asyncio.to_thread(self._tokens.current)

        async def replay() -> OpenAICodexCredentials:
            replacement = await asyncio.to_thread(self._tokens.after_rejection, credential)
            if replacement is None:
                # Replaying with the token that was just rejected would only cost another call.
                raise LoginRequired(
                    "ChatGPT rejected a refreshed token. Run `filo auth login` if this persists."
                )
            return _provider_credentials(replacement)

        return _provider_credentials(credential), replay


def _provider_credentials(credential: CodexCredential) -> OpenAICodexCredentials:
    return OpenAICodexCredentials(
        access_token=credential.access_token,
        refresh_token=credential.refresh_token,
        account_id=credential.account_id,
    )


def codex_model(
    store: MemoryStore,
    model_name: str,
    *,
    check_login: bool = True,
    transport: httpx2.BaseTransport | None = None,
) -> OpenAICodexModel:
    tokens = CodexTokenSource(store, transport=transport)
    if check_login:
        # Fail at startup rather than on the first message when login is needed.
        tokens.current()
    return OpenAICodexModel(
        model_name,
        provider=FiloCodexProvider(
            tokens,
            # Turns run on different event loops (the TUI uses a new worker thread per turn),
            # and a pooled connection bound to a closed loop fails, so no connection is kept
            # alive between requests.
            http_client=httpx2.AsyncClient(
                timeout=httpx2.Timeout(600, connect=5),
                limits=httpx2.Limits(max_keepalive_connections=0),
            ),
        ),
        settings=OpenAIResponsesModelSettings(
            thinking="medium",
            openai_text_verbosity="low",
        ),
    )


def _exchange_code(
    code: str,
    verifier: str,
    *,
    client: httpx2.Client | None = None,
    transport: httpx2.BaseTransport | None = None,
) -> CodexCredential:
    token = _request_json(
        TOKEN_URL,
        {
            "grant_type": "authorization_code",
            "client_id": CLIENT_ID,
            "code": code,
            "code_verifier": verifier,
            "redirect_uri": DEVICE_REDIRECT_URI,
        },
        form=True,
        client=client,
        transport=transport,
    )
    return _credential_from_token(token)


def _refresh(
    refresh_token: str,
    *,
    client: httpx2.Client | None = None,
    transport: httpx2.BaseTransport | None = None,
) -> CodexCredential:
    token = _request_json(
        TOKEN_URL,
        {
            "grant_type": "refresh_token",
            "refresh_token": refresh_token,
            "client_id": CLIENT_ID,
        },
        form=True,
        client=client,
        transport=transport,
    )
    return _credential_from_token(token)


def _credential_from_token(token: dict[str, object]) -> CodexCredential:
    access = _required_str(token, "access_token")
    refresh = _required_str(token, "refresh_token")
    expires_in = token.get("expires_in")
    if not isinstance(expires_in, int | float):
        raise AuthError("OpenAI token response is missing expires_in.")
    account_id = _account_id(access)
    return CodexCredential(
        access_token=access,
        refresh_token=refresh,
        expires_at=int(time.time() + expires_in),
        account_id=account_id,
    )


def _jwt_claims(token: str) -> Any:
    encoded = token.split(".")[1]
    encoded += "=" * (-len(encoded) % 4)
    return json.loads(base64.urlsafe_b64decode(encoded))


def _expires_at(token: str) -> int:
    """The token's unverified `exp` claim, or an hour from now when it has none."""
    try:
        expires = _jwt_claims(token)["exp"]
    except (IndexError, KeyError, TypeError, ValueError):
        expires = None
    if (
        isinstance(expires, int | float)
        and not isinstance(expires, bool)
        and math.isfinite(expires)
    ):
        return int(expires)
    return int(time.time()) + 3600


def _account_id(token: str) -> str:
    try:
        account_id = _jwt_claims(token)[JWT_CLAIM]["chatgpt_account_id"]
    except (IndexError, KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
        raise AuthError("The ChatGPT token does not contain an account ID.") from error
    if not isinstance(account_id, str) or not account_id:
        raise AuthError("The ChatGPT token contains an invalid account ID.")
    return account_id


def _post_request(
    client: httpx2.Client, url: str, payload: dict[str, object], *, form: bool
) -> httpx2.Response:
    if form:
        return client.post(url, data={key: str(value) for key, value in payload.items()})
    return client.post(url, json=payload)


def _request_json(
    url: str,
    payload: dict[str, object],
    *,
    form: bool = False,
    client: httpx2.Client | None = None,
    transport: httpx2.BaseTransport | None = None,
) -> dict[str, object]:
    try:
        if client is not None:
            response = _post_request(client, url, payload, form=form)
        elif transport is not None:
            with _auth_client(transport=transport) as scoped:
                response = _post_request(scoped, url, payload, form=form)
        else:
            response = _post_request(_default_client(), url, payload, form=form)
    except httpx2.TimeoutException:
        raise AuthError("OpenAI authentication request timed out.") from None
    except (httpx2.HTTPError, OSError) as error:
        raise AuthError(f"OpenAI authentication request failed ({type(error).__name__}).") from None
    if response.status_code >= 400:
        raise _HTTPError(response.status_code, response.text) from None
    try:
        result = response.json()
    except ValueError:
        raise AuthError("OpenAI authentication returned a malformed response.") from None
    if not isinstance(result, dict):
        raise AuthError("OpenAI authentication returned an invalid response.")
    return result


def _required_str(value: dict[str, object], key: str) -> str:
    result = value.get(key)
    if not isinstance(result, str) or not result:
        raise AuthError(f"OpenAI authentication response is missing {key}.")
    return result


def _error_code(body: str) -> str | None:
    try:
        parsed = json.loads(body)
    except (json.JSONDecodeError, ValueError):
        return None
    if not isinstance(parsed, dict):
        return None
    error = parsed.get("error")
    if isinstance(error, str):
        code: object = error
    elif isinstance(error, dict):
        code = error.get("code")
    else:
        code = None
    if isinstance(code, str) and _ERROR_CODE_RE.fullmatch(code):
        return code
    return None
