"""Forward schema migrations: ordered verified steps, concurrency, crashes, unknown versions."""

import hashlib
import hmac
import json
import sqlite3
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from cryptography.fernet import Fernet

from filo import memory
from filo.memory import (
    AEAD_VERSION,
    SCHEMA_STATEMENTS,
    ClaimFit,
    ClaimLifecycle,
    ClaimOrigin,
    EvidenceQuality,
    EvidenceRef,
    EvidenceRelation,
    InterventionRecord,
    InterventionState,
    MemoryError,
    MemoryItem,
    MemoryKind,
    MemoryStore,
    ProcessPreference,
    SessionRecord,
    SupportChoice,
    TelegramDelivery,
    WellbeingCheck,
)


def _old_store(directory: Path) -> MemoryStore:
    """A current-generation store holding one archived turn."""
    store = MemoryStore(directory)
    session = store.start_session()
    store.save_turn(session, "migration-marker user turn", "migration-marker reply", [])
    return store


def _next_generation(monkeypatch: pytest.MonkeyPatch, step) -> None:
    monkeypatch.setattr(memory, "SCHEMA_GENERATION", 3)
    monkeypatch.setattr(memory, "SCHEMA_VERSION", b"filo-3")
    monkeypatch.setattr(memory, "MIGRATIONS", {**memory.MIGRATIONS, 2: step})


def _messages(store: MemoryStore) -> list[str]:
    return [message["content"] for message in store.export()["messages"]]


def test_older_store_is_migrated_and_keeps_its_memory(tmp_path, monkeypatch) -> None:
    _old_store(tmp_path)

    def add_column(store: MemoryStore, database: sqlite3.Connection) -> None:
        database.execute("ALTER TABLE sessions ADD COLUMN migrated INTEGER NOT NULL DEFAULT 1")
        # A step can rewrite encrypted payloads through the store it receives.
        store._write_state("migrated", b"yes")

    _next_generation(monkeypatch, add_column)

    store = MemoryStore(tmp_path)

    assert _messages(store) == ["migration-marker user turn", "migration-marker reply"]
    assert store._read_state("schema_version") == b"filo-3"
    assert store._read_state("migrated") == b"yes"
    with sqlite3.connect(store.database_path) as database:
        columns = {row[1] for row in database.execute("PRAGMA table_info(sessions)")}
    assert "migrated" in columns
    # Opening again runs no step.
    _next_generation(monkeypatch, lambda store, database: pytest.fail("ran twice"))
    MemoryStore(tmp_path)


def test_failing_step_leaves_the_store_unchanged(tmp_path, monkeypatch) -> None:
    store = _old_store(tmp_path)
    before = store.export()

    def broken(store: MemoryStore, database: sqlite3.Connection) -> None:
        database.execute("DELETE FROM messages")
        raise RuntimeError("step failed")

    _next_generation(monkeypatch, broken)
    with pytest.raises(MemoryError, match="left unchanged"):
        MemoryStore(tmp_path)

    monkeypatch.undo()
    assert MemoryStore(tmp_path).export() == before


def test_migrated_store_failing_verification_is_rolled_back(tmp_path, monkeypatch) -> None:
    store = _old_store(tmp_path)
    before = store.export()

    def orphan(store: MemoryStore, database: sqlite3.Connection) -> None:
        database.execute(
            "INSERT INTO messages(session_id, role, created_at, payload) "
            "VALUES ('missing', 'user', '2026-01-01', x'00')"
        )

    _next_generation(monkeypatch, orphan)
    with pytest.raises(MemoryError, match="left unchanged"):
        MemoryStore(tmp_path)

    monkeypatch.undo()
    assert MemoryStore(tmp_path).export() == before


def test_concurrent_writer_waits_for_the_migration(tmp_path, monkeypatch) -> None:
    store = _old_store(tmp_path)
    seen = []

    def inspect(store: MemoryStore, database: sqlite3.Connection) -> None:
        writer = sqlite3.connect(store.database_path, timeout=0.1)
        try:
            writer.execute("DELETE FROM messages")
        except sqlite3.OperationalError as error:
            seen.append(str(error))
        finally:
            writer.close()

    _next_generation(monkeypatch, inspect)
    MemoryStore(tmp_path)

    assert seen == ["database is locked"]
    assert _messages(store) == ["migration-marker user turn", "migration-marker reply"]


CRASHING_MIGRATION = """
import os, sys
from pathlib import Path
from filo import memory

def crash(store, database):
    database.execute("DELETE FROM messages")
    os._exit(1)

memory.SCHEMA_GENERATION = 3
memory.SCHEMA_VERSION = b"filo-3"
memory.MIGRATIONS = {**memory.MIGRATIONS, 2: crash}
memory.MemoryStore(Path(sys.argv[1]))
"""


def test_process_dying_mid_migration_leaves_the_store_unchanged(tmp_path) -> None:
    store = _old_store(tmp_path)
    before = store.export()

    crashed = subprocess.run([sys.executable, "-c", CRASHING_MIGRATION, str(tmp_path)], check=False)

    assert crashed.returncode == 1
    assert MemoryStore(tmp_path).export() == before


def _open_in_thread(directory: Path, outcomes: list[object]) -> threading.Thread:
    def run() -> None:
        try:
            MemoryStore(directory)
            outcomes.append("opened")
        except Exception as error:  # recorded, so the test asserts on it
            outcomes.append(error)

    thread = threading.Thread(target=run)
    thread.start()
    return thread


def test_second_opener_waits_for_a_migration_and_runs_no_step(tmp_path, monkeypatch) -> None:
    _old_store(tmp_path)
    started = threading.Event()
    release = threading.Event()
    calls = []

    def slow(store: MemoryStore, database: sqlite3.Connection) -> None:
        calls.append(1)
        started.set()
        release.wait(5)

    _next_generation(monkeypatch, slow)
    first: list[object] = []
    second: list[object] = []
    first_thread = _open_in_thread(tmp_path, first)
    assert started.wait(5)
    second_thread = _open_in_thread(tmp_path, second)
    time.sleep(0.5)  # long enough for the second opener to block on the write lock
    assert second == []
    release.set()
    first_thread.join(10)
    second_thread.join(10)

    assert (first, second, calls) == (["opened"], ["opened"], [1])
    assert MemoryStore(tmp_path)._read_state("schema_version") == b"filo-3"


def test_older_filo_opening_mid_migration_is_rejected(tmp_path, monkeypatch) -> None:
    """A process running the previous release must not act on the marker it read before."""
    _old_store(tmp_path)
    started = threading.Event()
    release = threading.Event()

    def slow(store: MemoryStore, database: sqlite3.Connection) -> None:
        started.set()
        release.wait(20)

    _next_generation(monkeypatch, slow)
    outcomes: list[object] = []
    migrating = _open_in_thread(tmp_path, outcomes)
    assert started.wait(5)
    older = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "import sys; from pathlib import Path; from filo.memory import MemoryStore\n"
            "print('ready', flush=True)\n"
            "try:\n    MemoryStore(Path(sys.argv[1]))\nexcept Exception as error:\n"
            "    print(error)",
            str(tmp_path),
        ],
        stdout=subprocess.PIPE,
        text=True,
    )
    assert older.stdout is not None
    assert older.stdout.readline().strip() == "ready"
    time.sleep(0.5)  # imported; it is now waiting on the write lock
    release.set()
    migrating.join(10)
    output, _ = older.communicate(timeout=20)

    assert outcomes == ["opened"]
    assert "unknown or newer schema" in output


def test_older_store_in_a_relative_directory_is_migrated(tmp_path, monkeypatch) -> None:
    _old_store(tmp_path / "data")
    monkeypatch.chdir(tmp_path)
    _next_generation(monkeypatch, lambda store, database: None)

    store = MemoryStore(Path("data"))

    assert store._read_state("schema_version") == b"filo-3"


def test_newer_store_is_rejected_without_modification(tmp_path) -> None:
    store = _old_store(tmp_path)
    store._write_state("schema_version", b"filo-3")
    before = store.database_path.read_bytes()

    with pytest.raises(MemoryError, match="unknown or newer schema"):
        MemoryStore(tmp_path)

    assert store.database_path.read_bytes() == before


def test_process_started_before_an_upgrade_stops_writing(tmp_path, monkeypatch) -> None:
    running = _old_store(tmp_path)
    _next_generation(monkeypatch, lambda store, database: None)
    MemoryStore(tmp_path)
    monkeypatch.undo()  # back to the code the running process was started with

    with pytest.raises(MemoryError, match="upgraded by a newer Filo"):
        running.start_session()


def test_plain_connections_enforce_foreign_keys_and_secure_delete(tmp_path) -> None:
    store = MemoryStore(tmp_path)
    with store._connect() as database:
        assert database.execute("PRAGMA foreign_keys").fetchone() == (1,)
        assert database.execute("PRAGMA secure_delete").fetchone() == (1,)


def _build_filo_1_fixture(directory: Path) -> dict[str, str]:
    """Create a genuine filo-1 Fernet-encrypted database covering every table."""
    directory.mkdir(parents=True, exist_ok=True)
    key = Fernet.generate_key()
    fernet = Fernet(key)
    (directory / "memory.key").write_bytes(key)

    def enc(raw: bytes) -> bytes:
        return fernet.encrypt(raw)

    def enc_json(obj: object) -> bytes:
        return enc(json.dumps(obj, ensure_ascii=False).encode())

    def old_hmac(text: str) -> str:
        return hmac.new(key, text.encode(), hashlib.sha256).hexdigest()

    ts = "2026-10-01T10:00:00+00:00"
    session = SessionRecord(
        id="sess_v1_0001",
        started_at=ts,
        last_activity_at=ts,
        ended_at=ts,
        summary="Talked about late night sleep issues.",
        themes=["sleep"],
    )
    claim = MemoryItem(
        id="claim_v1_001",
        kind=MemoryKind.PATTERN,
        content="I wake up at night and cannot sleep",
        origin=ClaimOrigin.USER_STATEMENT,
        fit=ClaimFit.NOT_APPLICABLE,
        lifecycle=ClaimLifecycle.ACTIVE,
        evidence=[
            EvidenceRef(
                message_id=1,
                quote="I wake up at night and cannot sleep",
                relation=EvidenceRelation.SUPPORTS,
                quality=EvidenceQuality.EXACT_QUOTE,
                recorded_at=ts,
            )
        ],
        first_seen_at=ts,
        last_seen_at=ts,
        observed_at=ts,
    )
    intervention = InterventionRecord(
        id="intv_v1_0001",
        skill="take-a-small-step",
        description="Leave phone outside bedroom",
        state=InterventionState.AGREED,
        offered_at=ts,
        evidence_message_ids=[1],
        updated_at=ts,
    )
    pref = ProcessPreference(
        id="pref_v1_0001",
        content="Keep replies brief",
        evidence=EvidenceRef(
            message_id=1,
            quote="Keep replies brief",
            relation=EvidenceRelation.SUPPORTS,
            quality=EvidenceQuality.EXACT_QUOTE,
            recorded_at=ts,
        ),
        created_at=ts,
        updated_at=ts,
    )
    support = SupportChoice(
        id="supp_v1_0001",
        content="I want to speak with a counselor",
        evidence=EvidenceRef(
            message_id=1,
            quote="I want to speak with a counselor",
            relation=EvidenceRelation.SUPPORTS,
            quality=EvidenceQuality.EXACT_QUOTE,
            recorded_at=ts,
        ),
        created_at=ts,
        updated_at=ts,
    )
    check = WellbeingCheck(id="wb_v1_000001", created_at=ts, answers=[3, 2, 3, 2, 4])
    delivery = TelegramDelivery(chat_id=42, text="queued v1 reply")

    vec = np.asarray([0.0, 1.0, 0.0, 0.0], dtype="<f4").tobytes()
    db_path = directory / "filo.db"
    with sqlite3.connect(db_path) as db:
        db.executescript(SCHEMA_STATEMENTS)
        db.execute("PRAGMA user_version = 1")
        db.execute(
            "INSERT INTO state(name, payload) VALUES (?, ?)", ("schema_version", enc(b"filo-1"))
        )
        db.execute(
            "INSERT INTO state(name, payload) VALUES (?, ?)",
            ("secret:telegram_bot_token", enc(b"v1-secret-token")),
        )
        db.execute(
            "INSERT INTO sessions(id, started_at, last_activity_at, ended_at, payload) "
            "VALUES (?, ?, ?, ?, ?)",
            (session.id, ts, ts, ts, enc(session.model_dump_json().encode())),
        )
        db.execute(
            "INSERT INTO messages(id, session_id, role, created_at, payload) "
            "VALUES (1, ?, 'user', ?, ?)",
            (session.id, ts, enc_json({"content": "I wake up at night and cannot sleep"})),
        )
        db.execute(
            "INSERT INTO messages(id, session_id, role, created_at, payload) "
            "VALUES (2, ?, 'assistant', ?, ?)",
            (
                session.id,
                ts,
                enc_json({"content": "How long has that lasted?", "model_messages": []}),
            ),
        )
        db.execute(
            "INSERT INTO memory_items(id, kind, origin, fit, lifecycle, first_seen_at, "
            "last_seen_at, payload) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                claim.id,
                claim.kind.value,
                claim.origin.value,
                claim.fit.value,
                claim.lifecycle.value,
                ts,
                ts,
                enc(claim.model_dump_json().encode()),
            ),
        )
        db.execute(
            "INSERT INTO interventions(id, state, updated_at, payload) VALUES (?, ?, ?, ?)",
            (
                intervention.id,
                intervention.state.value,
                ts,
                enc(intervention.model_dump_json().encode()),
            ),
        )
        db.execute(
            "INSERT INTO process_preferences(id, updated_at, payload) VALUES (?, ?, ?)",
            (pref.id, ts, enc(pref.model_dump_json().encode())),
        )
        db.execute(
            "INSERT INTO support_choices(id, updated_at, payload) VALUES (?, ?, ?)",
            (support.id, ts, enc(support.model_dump_json().encode())),
        )
        db.execute(
            "INSERT INTO wellbeing_checks(id, created_at, payload) VALUES (?, ?, ?)",
            (check.id, ts, enc(check.model_dump_json().encode())),
        )
        db.execute(
            "INSERT INTO telegram_outbox(id, created_at, payload) VALUES (1, ?, ?)",
            (ts, enc(delivery.model_dump_json().encode())),
        )
        db.execute(
            "INSERT INTO semantic_index(entity_type, entity_id, model, content_hash, dimensions, "
            "payload) VALUES (?, ?, ?, ?, ?, ?)",
            ("claim", claim.id, "test:v1", old_hmac(claim.content), 4, enc(vec)),
        )
        db.execute(
            "INSERT INTO semantic_index(entity_type, entity_id, model, content_hash, dimensions, "
            "payload) VALUES (?, ?, ?, ?, ?, ?)",
            ("round", "1", "test:v1", f"round:1:{ts}", 4, enc(vec)),
        )
        db.execute(
            "INSERT INTO semantic_index(entity_type, entity_id, model, content_hash, dimensions, "
            "payload) VALUES (?, ?, ?, ?, ?, ?)",
            (
                "intervention",
                intervention.id,
                "test:v1",
                old_hmac(intervention.description),
                4,
                enc(vec),
            ),
        )
        db.execute(
            "INSERT INTO semantic_index(entity_type, entity_id, model, content_hash, dimensions, "
            "payload) VALUES (?, ?, ?, ?, ?, ?)",
            ("preference", pref.id, "test:v1", old_hmac(pref.content), 4, enc(vec)),
        )
        db.execute(
            "INSERT INTO semantic_index(entity_type, entity_id, model, content_hash, dimensions, "
            "payload) VALUES (?, ?, ?, ?, ?, ?)",
            ("support", support.id, "test:v1", old_hmac(support.content), 4, enc(vec)),
        )
    return {
        "session_id": session.id,
        "claim_id": claim.id,
        "intervention_id": intervention.id,
        "pref_id": pref.id,
        "support_id": support.id,
        "check_id": check.id,
    }


def test_filo_1_fernet_store_migrates_cleanly_to_filo_2_aead_and_float16(tmp_path) -> None:
    ids = _build_filo_1_fixture(tmp_path)

    class FixedEmbedder:
        def __init__(self) -> None:
            self.documents = 0

        def embed_documents_sync(self, docs: list[str]) -> SimpleNamespace:
            self.documents += len(docs)
            return SimpleNamespace(embeddings=[[0.0, 1.0, 0.0, 0.0] for _ in docs])

        def embed_query_sync(self, _query: str) -> SimpleNamespace:
            return SimpleNamespace(embeddings=[[0.0, 1.0, 0.0, 0.0]])

    embedder = FixedEmbedder()
    store = MemoryStore(tmp_path, embedding_model="test:v1", embedder=embedder)  # type: ignore[arg-type]

    assert store._read_state("schema_version") == b"filo-2"
    assert store.load_secret("telegram_bot_token") == b"v1-secret-token"
    assert [item.id for item in store.list_sessions()] == [ids["session_id"]]
    assert [item.id for item in store.list_claims()] == [ids["claim_id"]]
    assert [item.id for item in store.list_interventions()] == [ids["intervention_id"]]
    assert [item.id for item in store.list_process_preferences()] == [ids["pref_id"]]
    assert [item.id for item in store.list_support_choices()] == [ids["support_id"]]
    assert [item.id for item in store.list_wellbeing_checks()] == [ids["check_id"]]
    assert [item.text for _, item in store.list_telegram_output()] == ["queued v1 reply"]
    assert [m["content"] for m in store.export()["messages"]] == [
        "I wake up at night and cannot sleep",
        "How long has that lasted?",
    ]

    # Every encrypted row across all 10 tables now carries the filo-2 AEAD envelope byte.
    with sqlite3.connect(store.database_path) as db:
        assert db.execute("PRAGMA user_version").fetchone() == (2,)
        for table in (
            "state",
            "sessions",
            "messages",
            "memory_items",
            "interventions",
            "process_preferences",
            "support_choices",
            "wellbeing_checks",
            "telegram_outbox",
            "semantic_index",
        ):
            payloads = [row[0] for row in db.execute(f"SELECT payload FROM {table}").fetchall()]
            assert payloads, f"expected migrated rows in {table}"
            assert all(blob[:1] == AEAD_VERSION for blob in payloads)
        # Migrated vectors are packed as float16 (<f2) and bound to AAD.
        sem_rows = db.execute(
            "SELECT entity_type, entity_id, dimensions, payload FROM semantic_index"
        ).fetchall()
        for entity_type, entity_id, dimensions, payload in sem_rows:
            raw = store._decrypt(payload, aad=memory._aad("semantic_index", entity_type, entity_id))
            assert len(raw) == dimensions * 2

    # Claim and round vectors were migrated with recomputed HKDF HMAC hashes, so neither re-embeds.
    context = store.retrieve_case_context("night sleep")
    assert context.user_reports and context.user_reports[0].id == ids["claim_id"]
    assert context.relevant_excerpts and context.relevant_excerpts[0].message_id == 1
    assert embedder.documents == 0


def test_filo_1_migration_rolls_back_on_corrupted_row(tmp_path) -> None:
    _build_filo_1_fixture(tmp_path)
    db_path = tmp_path / "filo.db"
    with sqlite3.connect(db_path) as db:
        db.execute("UPDATE wellbeing_checks SET payload = x'deadbeef'")
    before = db_path.read_bytes()

    with pytest.raises(MemoryError, match="left unchanged"):
        MemoryStore(tmp_path)

    assert db_path.read_bytes() == before
    with sqlite3.connect(db_path) as db:
        assert db.execute("PRAGMA user_version").fetchone() == (1,)


def test_aead_aad_rejects_ciphertext_swaps_across_rows_tables_and_roles(tmp_path) -> None:
    store = MemoryStore(tmp_path)
    session = store.start_session()
    m1 = store.save_turn(session, "first user message", "first assistant reply", [])
    m2 = store.save_turn(session, "second user message", "second assistant reply", [])
    c1 = store.add_user_reports(
        [
            memory.UserReport(
                kind=MemoryKind.PATTERN,
                content="first user message",
                evidence_quote="first user message",
            )
        ],
        m1,
        "first user message",
    )[0]
    c2 = store.add_user_reports(
        [
            memory.UserReport(
                kind=MemoryKind.PATTERN,
                content="second user message",
                evidence_quote="second user message",
            )
        ],
        m2,
        "second user message",
    )[0]
    store.record_wellbeing_check([3, 3, 3, 3, 3])

    # 1. Swap ciphertext between two rows in the same table (memory_items).
    with sqlite3.connect(store.database_path) as db:
        p1 = db.execute("SELECT payload FROM memory_items WHERE id = ?", (c1.id,)).fetchone()[0]
        p2 = db.execute("SELECT payload FROM memory_items WHERE id = ?", (c2.id,)).fetchone()[0]
        db.execute("UPDATE memory_items SET payload = ? WHERE id = ?", (p2, c1.id))
        db.execute("UPDATE memory_items SET payload = ? WHERE id = ?", (p1, c2.id))
    with pytest.raises(MemoryError, match="cannot decrypt"):
        store.list_claims()
    # Restore claims so we can test the next tamper vector cleanly.
    with sqlite3.connect(store.database_path) as db:
        db.execute("UPDATE memory_items SET payload = ? WHERE id = ?", (p1, c1.id))
        db.execute("UPDATE memory_items SET payload = ? WHERE id = ?", (p2, c2.id))
    assert len(store.list_claims()) == 2

    # 2. Tamper role column on messages (relocating user ciphertext to assistant role).
    with sqlite3.connect(store.database_path) as db:
        db.execute("UPDATE messages SET role = 'assistant' WHERE id = ?", (m1,))
    with pytest.raises(MemoryError, match="cannot decrypt"):
        store.export()
    with sqlite3.connect(store.database_path) as db:
        db.execute("UPDATE messages SET role = 'user' WHERE id = ?", (m1,))

    # 3. Relocate a ciphertext from state into sessions (cross-table splice).
    with sqlite3.connect(store.database_path) as db:
        state_blob = db.execute(
            "SELECT payload FROM state WHERE name = 'schema_version'"
        ).fetchone()[0]
        orig_sess = db.execute(
            "SELECT payload FROM sessions WHERE id = ?", (session.id,)
        ).fetchone()[0]
        db.execute("UPDATE sessions SET payload = ? WHERE id = ?", (state_blob, session.id))
    with pytest.raises(MemoryError, match="cannot decrypt"):
        store.list_sessions()
    with sqlite3.connect(store.database_path) as db:
        db.execute("UPDATE sessions SET payload = ? WHERE id = ?", (orig_sess, session.id))

    # 4. Bit-flip ciphertext in wellbeing_checks.
    with sqlite3.connect(store.database_path) as db:
        wb_id, wb_blob = db.execute("SELECT id, payload FROM wellbeing_checks").fetchone()
        flipped = bytes([*wb_blob[:-1], wb_blob[-1] ^ 0xFF])
        db.execute("UPDATE wellbeing_checks SET payload = ? WHERE id = ?", (flipped, wb_id))
    with pytest.raises(MemoryError, match="cannot decrypt"):
        store.list_wellbeing_checks()


def test_forensic_deletion_wipes_markers_from_raw_sqlite_bytes(tmp_path) -> None:
    store = MemoryStore(tmp_path)
    session = store.start_session()
    store.save_turn(session, "forensic-secret-turn", "forensic-reply", [])
    store.save_secret("forensic_marker_secret", b"top-secret-token")
    session_marker = session.id.encode()
    secret_marker = b"secret:forensic_marker_secret"

    raw_before = store.database_path.read_bytes()
    assert session_marker in raw_before
    assert secret_marker in raw_before

    store.delete_secret("forensic_marker_secret")
    assert secret_marker not in store.database_path.read_bytes()

    assert store.delete_session(session.id)
    assert session_marker not in store.database_path.read_bytes()

    second = store.start_session()
    store.save_turn(second, "wipe-all-turn", "wipe-all-reply", [])
    second_marker = second.id.encode()
    assert second_marker in store.database_path.read_bytes()

    store.delete_all()
    assert second_marker not in store.database_path.read_bytes()


@pytest.mark.parametrize(
    "statement",
    [
        "CREATE TABLE pending_extractions (message_id INTEGER PRIMARY KEY)",
        "INSERT INTO memory_items VALUES ('a', 'fact', 'user_statement', 'not_applicable', "
        "'active', '2026-01-01', '2026-01-01', x'00')",
        "INSERT INTO semantic_index VALUES ('message', '1', 'm', 'h', 1, x'00')",
    ],
    ids=["split-arm-table", "fact-claim", "message-vectors"],
)
def test_a_development_store_from_before_w2_5_is_refused_unchanged(tmp_path, statement) -> None:
    path = MemoryStore(tmp_path).database_path
    with sqlite3.connect(path) as database:
        database.execute(statement)
    before = path.read_bytes()
    with pytest.raises(MemoryError, match="fresh data directory"):
        MemoryStore(tmp_path)
    assert path.read_bytes() == before
