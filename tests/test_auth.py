import asyncio
import base64
import inspect
import json
import subprocess
import sys
import threading
import time
from importlib.metadata import version
from pathlib import Path
from urllib.parse import parse_qs

import httpx2
import pytest
from pydantic_ai import Agent, models
from pydantic_ai.exceptions import ModelHTTPError
from pydantic_ai.models.openai_codex import OpenAICodexModel

import filo.auth as auth
from filo.auth import CodexCredential
from filo.cli import DEFAULT_CODEX_MODEL, main
from filo.memory import MemoryStore
from filo.process_lock import exclusive_lock

CODEX_URL = "https://chatgpt.com/backend-api/codex/responses"
LOGIN = "login required"


async def _post(client: httpx2.AsyncClient, **kwargs: object) -> int | str:
    """The response status, or LOGIN when the auth flow gave up without another request."""
    try:
        return (await client.post(CODEX_URL, **kwargs)).status_code  # type: ignore[arg-type]
    except auth.LoginRequired:
        return LOGIN


def _codex_client(
    tokens: auth.CodexTokenSource, transport: httpx2.MockTransport
) -> httpx2.AsyncClient:
    # The provider attaches PydanticAI's credential-injecting auth to the client it is given.
    client = httpx2.AsyncClient(transport=transport)
    auth.FiloCodexProvider(tokens, http_client=client)
    return client


def _token(account_id: str) -> str:
    payload = json.dumps(
        {"https://api.openai.com/auth": {"chatgpt_account_id": account_id}}
    ).encode()
    encoded = base64.urlsafe_b64encode(payload).decode().rstrip("=")
    return f"header.{encoded}.signature"


def test_device_login_saves_encrypted_tokens(tmp_path: Path) -> None:
    access = _token("account-123")
    seen_requests: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        seen_requests.append(request)
        url = str(request.url)
        if url == auth.DEVICE_USER_CODE_URL:
            assert request.headers["content-type"].startswith("application/json")
            return httpx2.Response(
                200, json={"device_auth_id": "device", "user_code": "ABCD", "interval": 1}
            )
        if url == auth.DEVICE_TOKEN_URL:
            return httpx2.Response(
                200, json={"authorization_code": "code", "code_verifier": "verifier"}
            )
        assert url == auth.TOKEN_URL
        assert request.headers["content-type"].startswith("application/x-www-form-urlencoded")
        form = parse_qs(request.content.decode())
        assert form["grant_type"] == ["authorization_code"]
        return httpx2.Response(
            200,
            json={
                "access_token": access,
                "refresh_token": "refresh-secret",
                "expires_in": 3600,
            },
        )

    messages: list[str] = []
    store = MemoryStore(tmp_path)

    credential = auth.login_codex(
        store,
        notify=messages.append,
        open_browser=lambda _url: None,
        sleep=lambda _seconds: None,
        monotonic=lambda: 0,
        transport=httpx2.MockTransport(handler),
    )

    assert credential.account_id == "account-123"
    assert auth.load_credential(store) == credential
    assert "ABCD" in messages[0]
    expected_ua = f"filo-cli/{version('filo-cli')}"
    assert [req.headers["user-agent"] for req in seen_requests] == [expected_ua] * 3
    database = (tmp_path / "filo.db").read_bytes()
    assert b"refresh-secret" not in database
    assert access.encode() not in database


def test_device_login_accepts_string_poll_interval(tmp_path: Path) -> None:
    access = _token("account-123")

    def handler(request: httpx2.Request) -> httpx2.Response:
        url = str(request.url)
        if url == auth.DEVICE_USER_CODE_URL:
            return httpx2.Response(
                200, json={"device_auth_id": "device", "user_code": "ABCD", "interval": " 5 "}
            )
        if url == auth.DEVICE_TOKEN_URL:
            return httpx2.Response(
                200, json={"authorization_code": "code", "code_verifier": "verifier"}
            )
        return httpx2.Response(
            200, json={"access_token": access, "refresh_token": "refresh", "expires_in": 3600}
        )

    sleeps: list[float] = []

    auth.login_codex(
        MemoryStore(tmp_path),
        notify=lambda _message: None,
        open_browser=lambda _url: None,
        sleep=sleeps.append,
        monotonic=lambda: 0,
        transport=httpx2.MockTransport(handler),
    )

    assert sleeps == [5.0]


def test_device_login_rejects_invalid_poll_interval(tmp_path: Path) -> None:
    transport = httpx2.MockTransport(
        lambda _req: httpx2.Response(
            200,
            json={"device_auth_id": "device", "user_code": "ABCD", "interval": "immediate"},
        )
    )

    with pytest.raises(auth.AuthError, match="invalid interval"):
        auth.login_codex(MemoryStore(tmp_path), transport=transport)


def test_device_login_respects_pending_and_slow_down(tmp_path: Path) -> None:
    access = _token("account-123")
    attempts = 0

    def handler(request: httpx2.Request) -> httpx2.Response:
        nonlocal attempts
        url = str(request.url)
        if url == auth.DEVICE_USER_CODE_URL:
            return httpx2.Response(
                200, json={"device_auth_id": "device", "user_code": "ABCD", "interval": 1}
            )
        if url == auth.DEVICE_TOKEN_URL:
            attempts += 1
            if attempts == 1:
                return httpx2.Response(400, json={"error": "deviceauth_authorization_pending"})
            if attempts == 2:
                return httpx2.Response(429, json={"error": {"code": "slow_down"}})
            return httpx2.Response(
                200, json={"authorization_code": "code", "code_verifier": "verifier"}
            )
        return httpx2.Response(
            200, json={"access_token": access, "refresh_token": "refresh", "expires_in": 3600}
        )

    sleeps: list[float] = []

    auth.login_codex(
        MemoryStore(tmp_path),
        notify=lambda _message: None,
        open_browser=lambda _url: None,
        sleep=sleeps.append,
        monotonic=lambda: 0,
        transport=httpx2.MockTransport(handler),
    )

    assert sleeps == [1.0, 1.0, 6.0]


def test_expired_token_is_refreshed_when_building_model(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path)
    auth.save_credential(
        store,
        CodexCredential(
            access_token=_token("old-account"),
            refresh_token="old-refresh",
            expires_at=0,
            account_id="old-account",
        ),
    )
    refreshed_access = _token("new-account")

    def handler(request: httpx2.Request) -> httpx2.Response:
        assert str(request.url) == auth.TOKEN_URL
        assert request.headers["content-type"].startswith("application/x-www-form-urlencoded")
        form = parse_qs(request.content.decode())
        assert form["refresh_token"] == ["old-refresh"]
        return httpx2.Response(
            200,
            json={
                "access_token": refreshed_access,
                "refresh_token": "new-refresh",
                "expires_in": 3600,
            },
        )

    model = auth.codex_model(store, "gpt-5.6-sol", transport=httpx2.MockTransport(handler))

    assert model.model_name == "gpt-5.6-sol"
    assert auth.load_credential(store).account_id == "new-account"  # type: ignore[union-attr]


def test_logout_deletes_credentials(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path)
    auth.save_credential(
        store,
        CodexCredential(
            access_token=_token("account"),
            refresh_token="refresh",
            expires_at=1,
            account_id="account",
        ),
    )

    auth.logout_codex(store)

    assert auth.load_credential(store) is None


def _credential(account: str, expires_at: int, refresh: str = "refresh") -> CodexCredential:
    return CodexCredential(
        access_token=_token(account),
        refresh_token=refresh,
        expires_at=expires_at,
        account_id=account,
    )


def test_token_source_refreshes_once_the_clock_passes_expiry(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path)
    auth.save_credential(store, _credential("first", expires_at=1_000, refresh="first-refresh"))
    now = [500.0]
    spent: list[str] = []

    def refresh(token: str) -> CodexCredential:
        spent.append(token)
        return _credential("second", expires_at=int(now[0]) + 3_600, refresh="second-refresh")

    tokens = auth.CodexTokenSource(store, clock=lambda: now[0], refresh=refresh)

    assert tokens.current().account_id == "first"
    now[0] = 1_000 - auth.REFRESH_MARGIN_SECONDS
    assert tokens.current().account_id == "second"
    assert tokens.current().account_id == "second"
    assert spent == ["first-refresh"]
    assert auth.load_credential(store).refresh_token == "second-refresh"  # type: ignore[union-attr]


def test_unauthorized_response_triggers_exactly_one_refresh_and_retry(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path)
    auth.save_credential(store, _credential("stale", expires_at=10**10))
    spent: list[str] = []

    def refresh(token: str) -> CodexCredential:
        spent.append(token)
        return _credential("fresh", expires_at=10**10, refresh=f"refresh-{len(spent)}")

    seen: list[tuple[str, str]] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        seen.append((request.headers["Authorization"], request.headers["chatgpt-account-id"]))
        if request.headers["Authorization"] == f"Bearer {_token('stale')}":
            return httpx2.Response(401)
        return httpx2.Response(200, json={"ok": True})

    rejected: list[httpx2.Request] = []

    def reject(request: httpx2.Request) -> httpx2.Response:
        rejected.append(request)
        return httpx2.Response(401)

    async def call(rejecting: bool) -> int | str:
        transport = httpx2.MockTransport(reject if rejecting else handler)
        tokens = auth.CodexTokenSource(store, refresh=refresh)
        async with _codex_client(tokens, transport) as client:
            return await _post(client, json={"input": "x"})

    assert asyncio.run(call(rejecting=False)) == 200
    assert spent == ["refresh"]
    assert seen == [(f"Bearer {_token('stale')}", "stale"), (f"Bearer {_token('fresh')}", "fresh")]

    assert asyncio.run(call(rejecting=True)) == LOGIN
    assert spent == ["refresh"]  # the stored token came from a 401, so no further rotation
    assert len(rejected) == 1  # and the rejected token is not sent a second time


def test_codex_model_uses_the_pydantic_ai_codex_provider(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path)
    auth.save_credential(store, _credential("account", expires_at=10**10))

    model = auth.codex_model(store, "gpt-5.6-sol")

    assert isinstance(model, OpenAICodexModel)
    assert isinstance(model._provider, auth.FiloCodexProvider)
    assert _token("account") not in repr(model.client.api_key)


def test_default_codex_model_keeps_encrypted_reasoning(tmp_path: Path) -> None:
    model_name = DEFAULT_CODEX_MODEL.removeprefix("codex:")
    model = auth.codex_model(MemoryStore(tmp_path), model_name, check_login=False)

    assert model.profile.get("openai_supports_reasoning")
    assert model.profile.get("openai_supports_encrypted_reasoning_content")


def test_codex_model_can_defer_the_login_check(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path)

    with pytest.raises(auth.LoginRequired):
        auth.codex_model(store, "gpt-5.6-sol")

    assert isinstance(auth.codex_model(store, "gpt-5.6-sol", check_login=False), OpenAICodexModel)


def test_missing_login_reaches_the_caller_without_sdk_retries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # No request leaves the process: the auth flow stops it before the transport.
    monkeypatch.setattr(models, "ALLOW_MODEL_REQUESTS", True)
    store = MemoryStore(tmp_path)
    agent = Agent(auth.codex_model(store, "gpt-5.6-sol", check_login=False))

    with pytest.raises(auth.LoginRequired):
        agent.run_sync("hello")


_RACE = """
import sys, time
from pathlib import Path
import filo.auth as auth
from filo.cli import main
from filo.memory import MemoryStore

directory, counter, go, access = sys.argv[1:5]

def refresh(token):
    with open(counter, "a") as handle:
        handle.write(token + "\\n")
    time.sleep(0.5)
    return auth.CodexCredential(
        access_token=access, refresh_token="rotated", expires_at=int(time.time()) + 3600,
        account_id="racer",
    )

tokens = auth.CodexTokenSource(MemoryStore(Path(directory)), refresh=refresh)
while not Path(go).exists():
    time.sleep(0.01)
print(tokens.current().refresh_token)
"""


def test_concurrent_processes_spend_the_refresh_token_once(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path / "data")
    auth.save_credential(store, _credential("racer", expires_at=0, refresh="single-use"))
    counter = tmp_path / "refreshes"
    go = tmp_path / "go"
    racers = [
        subprocess.Popen(
            [
                sys.executable,
                "-c",
                _RACE,
                str(store.directory),
                str(counter),
                str(go),
                _token("racer"),
            ],
            stdout=subprocess.PIPE,
            text=True,
        )
        for _ in range(2)
    ]
    time.sleep(1.0)
    go.touch()
    outputs = [racer.communicate(timeout=60)[0].strip() for racer in racers]

    assert [racer.returncode for racer in racers] == [0, 0]
    assert outputs == ["rotated", "rotated"]
    assert counter.read_text().splitlines() == ["single-use"]


def test_tokens_stay_out_of_errors_and_representations(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    store = MemoryStore(tmp_path)
    credential = _credential("account", expires_at=0, refresh="refresh-secret-value")
    auth.save_credential(store, credential)
    leaked_body = '{"error": {"code": "invalid_grant", "message": "refresh-secret-value"}}'

    transport = httpx2.MockTransport(
        lambda _req: httpx2.Response(
            400, content=leaked_body.encode(), headers={"content-type": "application/json"}
        )
    )

    with pytest.raises(auth.AuthError) as raised:
        auth.codex_model(store, "gpt-5.6-sol", transport=transport)

    assert not hasattr(raised.value, "body")
    assert raised.value.__cause__ is None
    rendered = f"{raised.value} {raised.value!r} {vars(raised.value)!r} {credential!r} {credential}"
    assert "invalid_grant" in str(raised.value)
    for secret in ("refresh-secret-value", credential.access_token):
        assert secret not in rendered
    assert "refresh-secret-value" not in capsys.readouterr().out


def test_network_and_malformed_auth_errors_never_leak_secrets(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path)
    auth.save_credential(store, _credential("account", expires_at=0, refresh="top-secret-refresh"))

    def failing_connect(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ConnectError("dial failed with top-secret-refresh", request=request)

    with pytest.raises(auth.AuthError) as connect_err:
        auth.codex_model(store, "gpt-5.6-sol", transport=httpx2.MockTransport(failing_connect))
    assert "top-secret-refresh" not in str(connect_err.value)
    assert connect_err.value.__cause__ is None

    def failing_timeout(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ReadTimeout("timeout carrying top-secret-refresh", request=request)

    with pytest.raises(auth.AuthError, match="timed out") as timeout_err:
        auth.codex_model(store, "gpt-5.6-sol", transport=httpx2.MockTransport(failing_timeout))
    assert "top-secret-refresh" not in str(timeout_err.value)
    assert timeout_err.value.__cause__ is None

    malformed = httpx2.MockTransport(
        lambda _req: httpx2.Response(200, content=b"not-json top-secret-refresh")
    )
    with pytest.raises(auth.AuthError, match="malformed") as malformed_err:
        auth.codex_model(store, "gpt-5.6-sol", transport=malformed)
    assert "top-secret-refresh" not in str(malformed_err.value)
    assert malformed_err.value.__cause__ is None


def test_login_codex_pools_one_httpx2_client_across_flow(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    access = _token("pooled-account")
    created_clients: list[httpx2.Client] = []
    real_auth_client = auth._auth_client

    def spy_client(*, transport: httpx2.BaseTransport | None = None) -> httpx2.Client:
        client = real_auth_client(transport=transport)
        created_clients.append(client)
        return client

    monkeypatch.setattr(auth, "_auth_client", spy_client)

    def handler(request: httpx2.Request) -> httpx2.Response:
        url = str(request.url)
        if url == auth.DEVICE_USER_CODE_URL:
            return httpx2.Response(
                200, json={"device_auth_id": "device", "user_code": "POOL", "interval": 1}
            )
        if url == auth.DEVICE_TOKEN_URL:
            return httpx2.Response(
                200, json={"authorization_code": "code", "code_verifier": "verifier"}
            )
        return httpx2.Response(
            200, json={"access_token": access, "refresh_token": "refresh", "expires_in": 3600}
        )

    auth.login_codex(
        MemoryStore(tmp_path),
        notify=lambda _msg: None,
        open_browser=lambda _url: None,
        sleep=lambda _s: None,
        monotonic=lambda: 0,
        transport=httpx2.MockTransport(handler),
    )

    assert len(created_clients) == 1
    assert created_clients[0].is_closed


def test_repeated_unauthorized_responses_refresh_only_once(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path)
    auth.save_credential(store, _credential("stale", expires_at=10**10))
    spent: list[str] = []

    def refresh(token: str) -> CodexCredential:
        spent.append(token)
        return _credential("fresh", expires_at=10**10, refresh=f"refresh-{len(spent)}")

    tokens = auth.CodexTokenSource(store, refresh=refresh)

    sent: list[httpx2.Request] = []

    def reject(request: httpx2.Request) -> httpx2.Response:
        sent.append(request)
        return httpx2.Response(401)

    async def calls() -> list[int | str]:
        async with _codex_client(tokens, httpx2.MockTransport(reject)) as client:
            return [await _post(client) for _ in range(3)]

    assert asyncio.run(calls()) == [401, LOGIN, LOGIN]
    assert spent == ["refresh"]  # a refreshed token that is still rejected is not rotated again
    assert len(sent) == 4  # one replay after the single refresh, then one request per call


def test_logout_takes_effect_in_a_running_token_source(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path)
    auth.save_credential(store, _credential("account", expires_at=10**10))
    tokens = auth.CodexTokenSource(store)

    auth.logout_codex(store)

    with pytest.raises(auth.AuthError, match="Not logged in"):
        tokens.current()


def test_login_waits_for_a_refresh_holding_the_lock(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path)
    access = _token("new-login")

    def handler(request: httpx2.Request) -> httpx2.Response:
        url = str(request.url)
        if url == auth.DEVICE_USER_CODE_URL:
            return httpx2.Response(
                200, json={"device_auth_id": "device", "user_code": "ABCD", "interval": 1}
            )
        if url == auth.DEVICE_TOKEN_URL:
            return httpx2.Response(
                200, json={"authorization_code": "code", "code_verifier": "verifier"}
            )
        return httpx2.Response(
            200, json={"access_token": access, "refresh_token": "refresh", "expires_in": 3600}
        )

    login = threading.Thread(
        target=auth.login_codex,
        args=(store,),
        kwargs={
            "notify": lambda _message: None,
            "open_browser": lambda _url: None,
            "sleep": lambda _seconds: None,
            "monotonic": lambda: 0,
            "transport": httpx2.MockTransport(handler),
        },
    )

    with exclusive_lock(store.directory / auth.LOCK_NAME):
        login.start()
        login.join(timeout=0.5)
        assert login.is_alive()
        assert auth.load_credential(store) is None
    login.join(timeout=10)

    assert not login.is_alive()
    assert auth.load_credential(store).account_id == "new-login"  # type: ignore[union-attr]


def test_a_second_process_does_not_refresh_a_token_issued_after_rejection(
    tmp_path: Path,
) -> None:
    store = MemoryStore(tmp_path)
    auth.save_credential(store, _credential("stale", expires_at=10**10))
    spent: list[str] = []

    def refresh(token: str) -> CodexCredential:
        spent.append(token)
        return _credential("fresh", expires_at=10**10, refresh=f"refresh-{len(spent)}")

    async def rejected_request(tokens: auth.CodexTokenSource) -> int | str:
        transport = httpx2.MockTransport(lambda _request: httpx2.Response(401))
        async with _codex_client(tokens, transport) as client:
            return await _post(client)

    listener = auth.CodexTokenSource(store, refresh=refresh)
    chat = auth.CodexTokenSource(store, refresh=refresh)  # separate state, as in another process

    assert asyncio.run(rejected_request(listener)) == 401
    assert asyncio.run(rejected_request(chat)) == LOGIN
    assert asyncio.run(rejected_request(listener)) == LOGIN

    assert spent == ["refresh"]
    assert auth.load_credential(store).issued_after_rejection  # type: ignore[union-attr]


def test_delete_data_waits_for_an_in_flight_refresh(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path)
    auth.save_credential(store, _credential("account", expires_at=0))
    refreshing = threading.Event()
    release = threading.Event()

    def slow_refresh(token: str) -> CodexCredential:
        refreshing.set()
        release.wait(10)
        return _credential("account", expires_at=10**10, refresh="rotated")

    tokens: list[CodexCredential] = []
    refresher = threading.Thread(
        target=lambda: tokens.append(auth.CodexTokenSource(store, refresh=slow_refresh).current())
    )
    refresher.start()
    assert refreshing.wait(10)
    deleter = threading.Thread(
        target=main, args=(["--data-dir", str(tmp_path), "delete-data", "--yes"],)
    )
    deleter.start()
    deleter.join(timeout=0.5)
    assert deleter.is_alive()  # blocked on the refresh lock

    release.set()
    refresher.join(10)
    deleter.join(10)

    assert not deleter.is_alive()
    assert auth.load_credential(store) is None


def test_codex_request_carries_the_token_and_the_codex_dialect(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The request goes to a mock transport, never the network.
    monkeypatch.setattr(models, "ALLOW_MODEL_REQUESTS", True)
    store = MemoryStore(tmp_path)
    auth.save_credential(store, _credential("account", expires_at=10**10))
    seen: list[httpx2.Request] = []

    def reject(request: httpx2.Request) -> httpx2.Response:
        seen.append(request)
        return httpx2.Response(400, json={"error": {"message": "stop here"}})

    client = httpx2.AsyncClient(transport=httpx2.MockTransport(reject))
    provider = auth.FiloCodexProvider(auth.CodexTokenSource(store), http_client=client)
    agent = Agent(OpenAICodexModel("gpt-5.6-sol", provider=provider))

    with pytest.raises(ModelHTTPError):
        agent.run_sync("hello")

    (request,) = seen
    body = json.loads(request.content)
    assert str(request.url) == CODEX_URL
    assert request.headers["Authorization"] == f"Bearer {_token('account')}"
    assert request.headers["chatgpt-account-id"] == "account"
    assert body["store"] is False
    assert body["stream"] is True


def test_codex_chat_session_sends_conversation_id_affinity_on_first_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from filo.chat import ChatSession
    from filo.protocol import ProtocolPack

    monkeypatch.setattr(models, "ALLOW_MODEL_REQUESTS", True)
    store = MemoryStore(tmp_path)
    auth.save_credential(store, _credential("account", expires_at=10**10))
    seen: list[httpx2.Request] = []

    def reject(request: httpx2.Request) -> httpx2.Response:
        seen.append(request)
        return httpx2.Response(400, json={"error": {"message": "stop here"}})

    client = httpx2.AsyncClient(transport=httpx2.MockTransport(reject))
    provider = auth.FiloCodexProvider(auth.CodexTokenSource(store), http_client=client)
    codex = OpenAICodexModel("gpt-5.6-sol", provider=provider)
    pack = ProtocolPack.load(Path("protocols/transdiagnostic"))

    with pytest.raises(Exception):  # noqa: B017
        ChatSession(codex, pack, store, "en-US").respond("Hello Codex")

    (request,) = seen
    body = json.loads(request.content)
    active = store.active_session()
    assert active is not None
    assert request.headers["session-id"] == active.id
    assert request.headers["thread-id"] == active.id
    assert request.headers["x-client-request-id"] == active.id
    assert body["prompt_cache_key"] == active.id


def test_token_source_is_a_pydantic_ai_credential_source(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path)
    auth.save_credential(store, _credential("account", expires_at=10**10))
    tokens = auth.CodexTokenSource(store)

    loaded = asyncio.run(tokens.load())

    assert loaded.account_id == "account"
    assert loaded.access_token == _token("account")
    assert _token("account") not in repr(loaded)

    # Only a provider whose hook was bypassed would save on its own; the login must survive it.
    rotated = auth.OpenAICodexCredentials(
        access_token=_token("account"), refresh_token="rotated", account_id="account"
    )
    asyncio.run(tokens.save(rotated))

    stored = auth.load_credential(store)
    assert stored is not None
    assert stored.refresh_token == "rotated"
    assert stored.expires_at > time.time()


def test_the_codex_auth_flow_still_calls_the_overridden_hook() -> None:
    # FiloCodexProvider keeps #49's guarantees by overriding this private hook. If a PydanticAI
    # upgrade stops calling it, the built-in in-memory refresh would run instead: fail here.
    from pydantic_ai.providers._oauth_provider import (
        OAuthCredentialsAuth,
        OAuthCredentialsProvider,
    )
    from pydantic_ai.providers.openai_codex import OpenAICodexProvider

    assert issubclass(OpenAICodexProvider, OAuthCredentialsProvider)
    assert "_prepare_request_credentials" in inspect.getsource(OAuthCredentialsAuth.async_auth_flow)
    assert "_prepare_request_credentials" in vars(OAuthCredentialsProvider)
    assert "_prepare_request_credentials" in vars(auth.FiloCodexProvider)
