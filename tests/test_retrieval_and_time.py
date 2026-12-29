"""Retrieval engine, forgetting reach, and time continuity (W2.1, W2.2). Synthetic data only."""

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import ValidationError
from pydantic_ai import ModelRequest, models
from pydantic_ai.models.function import DeltaToolCall, FunctionModel

from filo.chat import (
    CASE_CONTEXT_PREAMBLE,
    CONSOLIDATION_CHUNK_CHARS,
    ChatSession,
    SessionReflection,
    _transcript_chunks,
)
from filo.memory import (
    MAX_ROUND_EMBEDDINGS_PER_RETRIEVAL,
    ROUND_TEXT_CACHE_SIZE,
    ClaimCorrection,
    InterventionState,
    MemoryItem,
    MemoryKind,
    MemoryMode,
    MemoryStore,
    RetentionPolicy,
    TimeExpression,
    TimePrecision,
    UserReport,
    _aad,
    _bm25_passes,
    _bm25_scores,
    _named_tokens,
    _token_list,
    _tokens,
    time_expression_problem,
)
from filo.protocol import ProtocolPack

models.ALLOW_MODEL_REQUESTS = False
ROOT = Path("protocols/transdiagnostic")
STORY = "my brother crashed the boat at the lake"


class CountingEmbedder:
    """Topic vectors: one axis per concept, and a shared axis for everything else."""

    concepts = (
        ("boat", "lake", "barca", "lago", "sailing"),
        ("sleep", "night", "sonno"),
        ("call", "phone", "telefon"),
    )

    def __init__(self) -> None:
        self.queries: list[str] = []
        self.documents = 0

    def _vector(self, text: str) -> list[float]:
        folded = text.casefold()
        for index, terms in enumerate(self.concepts):
            if any(term in folded for term in terms):
                return [float(position == index) for position in range(4)]
        return [0.0, 0.0, 0.0, 1.0]

    def embed_documents_sync(self, documents: list[str]) -> SimpleNamespace:
        self.documents += len(documents)
        return SimpleNamespace(embeddings=[self._vector(value) for value in documents])

    def embed_query_sync(self, query: str) -> SimpleNamespace:
        self.queries.append(query)
        return SimpleNamespace(embeddings=[self._vector(query)])


def _store(tmp_path, embedder: Any | None = None) -> MemoryStore:
    return MemoryStore(
        tmp_path,
        embedding_model="test:concept",
        embedder=embedder or CountingEmbedder(),
    )


def _pack() -> ProtocolPack:
    return ProtocolPack.load(ROOT)


def _tool(name: str, arguments: dict[str, Any]) -> dict[int, DeltaToolCall]:
    return {0: DeltaToolCall(name=name, json_args=json.dumps(arguments), tool_call_id="call")}


def _has_return(messages: list[Any], tool: str) -> bool:
    return any(
        getattr(part, "part_kind", "") == "tool-return"
        and getattr(part, "outcome", None) == "success"
        and getattr(part, "tool_name", "") == tool
        for message in messages
        for part in message.parts
    )


def _visible(store: MemoryStore, query: str) -> str:
    """Everything a retrieval returns, as the model would receive it."""
    return store.retrieve_case_context(query).model_dump_json().casefold()


def _story_store(tmp_path, when: datetime) -> tuple[MemoryStore, str]:
    """A closed session whose story never became a claim, then one about something else."""
    store = _store(tmp_path)
    session = store.start_session(when)
    store.save_turn(
        session,
        f"Last summer {STORY} and nobody was hurt",
        "That sounds frightening. How was the boat afterwards?",
        [],
        when,
    )
    store.save_turn(
        session,
        "I keep thinking about the lake",
        f"You mentioned that {STORY}; it is still on your mind.",
        [],
        when + timedelta(minutes=5),
    )
    store.close_session(
        session,
        summary="A family accident during a holiday came up.",
        themes=["family accident"],
        now=when + timedelta(minutes=10),
    )
    return store, session.id


def test_rounds_beyond_the_last_thousand_user_messages_are_retrievable(tmp_path) -> None:
    embedder = CountingEmbedder()
    store = _store(tmp_path, embedder)
    start = datetime.now(UTC) - timedelta(days=900)
    session = store.start_session(start)
    with store.transaction():
        store.save_turn(
            session,
            "The greenhouse tomatoes finally ripened at night",
            "What did that mean to you?",
            [],
            start,
        )
        for index in range(1_050):
            store.save_turn(session, f"filler {index}", "ok", [], start + timedelta(minutes=index))
    # Indexing a large unindexed archive is spread across retrievals instead of one turn, and
    # the oldest round is found once indexing reaches it.
    for _ in range(1_051 // MAX_ROUND_EMBEDDINGS_PER_RETRIEVAL + 1):
        before = embedder.documents
        context = store.retrieve_case_context("greenhouse tomatoes at night")
        assert embedder.documents - before <= MAX_ROUND_EMBEDDINGS_PER_RETRIEVAL
    assert context.relevant_excerpts[0].quote == "The greenhouse tomatoes finally ripened at night"
    assert context.relevant_excerpts[0].assistant_reply == "What did that mean to you?"


def test_assistant_reply_is_part_of_the_indexed_round(tmp_path) -> None:
    store = _store(tmp_path)
    session = store.start_session()
    store.save_turn(session, "Something happened today", "Was it on the lake again?", [])
    assert store.retrieve_case_context("sailing").relevant_excerpts[0].quote == (
        "Something happened today"
    )


def test_query_is_embedded_once_and_vectors_are_packed_and_cached(tmp_path) -> None:
    embedder = CountingEmbedder()
    store = _store(tmp_path, embedder)
    session = store.start_session()
    message_id = store.save_turn(session, "I sleep badly at night", "Since when?", [])
    store.add_user_reports(
        [
            UserReport(
                kind=MemoryKind.PATTERN,
                content="I sleep badly at night",
                evidence_quote="I sleep badly at night",
            )
        ],
        message_id,
        "I sleep badly at night",
    )
    store.close_session(session, summary="Sleep came up.")
    store.retrieve_case_context("my night was bad")
    assert len(embedder.queries) == 1
    indexed = embedder.documents
    # Repeated identical query hits the in-process query-vector LRU cache.
    store.retrieve_case_context("my night was bad")
    assert len(embedder.queries) == 1
    assert embedder.documents == indexed
    # A fresh process rebuilds its cache from the packed float16 index, not the embedder.
    rebuilt = _store(tmp_path, embedder)
    rebuilt.retrieve_case_context("my night was bad")
    assert embedder.documents == indexed
    with store._connect() as database:
        rows = database.execute(
            "SELECT entity_type, entity_id, dimensions, payload FROM semantic_index"
        ).fetchall()
    for entity_type, entity_id, dimensions, payload in rows:
        raw = store._decrypt(payload, aad=_aad("semantic_index", entity_type, entity_id))
        assert len(raw) == dimensions * 2


def test_an_unpacked_legacy_vector_is_rebuilt(tmp_path) -> None:
    embedder = CountingEmbedder()
    store = _store(tmp_path, embedder)
    store.save_turn(store.start_session(), "I sleep badly at night", "Since when?", [])
    store.retrieve_case_context("night")
    with store._connect() as database:
        entity_type, entity_id = database.execute(
            "SELECT entity_type, entity_id FROM semantic_index"
        ).fetchone()
        database.execute(
            "UPDATE semantic_index SET payload = ? WHERE entity_type = ? AND entity_id = ?",
            (
                store._encrypt_json(
                    {"vector": [0.0, 1.0, 0.0, 0.0]},
                    aad=_aad("semantic_index", entity_type, entity_id),
                ),
                entity_type,
                entity_id,
            ),
        )
    before = embedder.documents
    assert _store(tmp_path, embedder).retrieve_case_context("night").relevant_excerpts
    assert embedder.documents == before + 1


def test_semantic_floor_filters_unrelated_items(tmp_path) -> None:
    class Fixed(CountingEmbedder):
        def _vector(self, text: str) -> list[float]:
            # Every document sits at cosine 0.3 from the query: above the old 0.20 floor.
            if "query" in text:
                return [1.0, 0.0]
            return [0.3, (1 - 0.09) ** 0.5]

    store = _store(tmp_path, Fixed())
    store.save_turn(store.start_session(), "I repainted the fence", "How did it go?", [])
    assert store.retrieve_case_context("query about something").relevant_excerpts == []


def test_envelope_query_includes_recent_user_turns(tmp_path) -> None:
    store = _store(tmp_path)
    session = store.start_session()
    store.save_turn(session, "My sister Giulia called", "What did she say?", [])
    chat = ChatSession(FunctionModel(lambda *_: None), _pack(), store, "en-US")
    query = chat._retrieval_query(session, "And what about her?")
    assert query.endswith("And what about her?")
    assert "My sister Giulia called" in query
    assert chat._retrieval_query(session, "x" * 3_000) == "x" * 3_000


def test_forgetting_a_claim_reaches_every_round_and_summary_that_carried_it(tmp_path) -> None:
    when = datetime.now(UTC) - timedelta(days=30)
    store, session_id = _story_store(tmp_path, when)
    first = store.list_sessions()[0]
    message_id = store.export()["messages"][0]["id"]
    claim = store.add_user_reports(
        [UserReport(kind=MemoryKind.PATTERN, content=STORY, evidence_quote=STORY)],
        message_id,
        f"Last summer {STORY} and nobody was hurt",
        when,
    )[0]
    assert first.summary
    store.forget_claim(claim.id)
    for query in (STORY, "boat lake", "the accident with my brother"):
        assert "boat" not in _visible(store, query)
    assert store.consolidation_rounds(session_id) == []
    closed = next(item for item in store.list_sessions() if item.id == session_id)
    assert closed.summary == "" and closed.themes == []
    with store._connect() as database:
        assert not database.execute(
            "SELECT 1 FROM semantic_index WHERE entity_type = 'round'"
        ).fetchall()


def test_correction_suppresses_later_rounds_repeating_the_superseded_wording(tmp_path) -> None:
    store = _store(tmp_path)
    session = store.start_session()
    old = "I drink coffee at midnight every day"
    first = store.save_turn(session, old, "Noted.", [])
    claim = store.add_user_reports(
        [UserReport(kind=MemoryKind.PATTERN, content=old, evidence_quote=old)], first, old
    )[0]
    store.save_turn(session, "Anyway", f"You said: {old}.", [])
    correction = "No, I only drink tea"
    second = store.save_turn(session, correction, "Thanks for correcting me.", [])
    store.correct_claim(
        ClaimCorrection(
            memory_id=claim.id,
            correction_quote=correction,
            replacement_quote="I only drink tea",
        ),
        second,
        correction,
    )
    assert "midnight" not in _visible(store, "coffee at midnight")


def _forget_turn(store: MemoryStore, mode: MemoryMode, request: str, quote: str) -> str:
    async def stream(messages: list[Any], _info: Any):
        if _has_return(messages, "forget_content"):
            yield "Done. I will not bring that up again."
        else:
            yield _tool(
                "forget_content",
                {"request_quote": "please forget", "content_quotes": [quote]},
            )

    chat = ChatSession(
        FunctionModel(stream_function=stream), _pack(), store, "en-US", memory_mode=mode
    )
    return chat.respond(request).text


@pytest.mark.parametrize("mode", [MemoryMode.STANDARD, MemoryMode.TRANSCRIPT_ONLY])
def test_in_chat_forget_request_suppresses_content_that_never_became_a_claim(
    tmp_path, mode: MemoryMode
) -> None:
    when = datetime.now(UTC) - timedelta(days=3)
    store, session_id = _story_store(tmp_path, when)
    assert "boat" in _visible(store, "boat lake")
    _forget_turn(store, mode, "Please forget what I said about the boat.", STORY)
    for query in (STORY, "boat lake", "the accident with my brother", "hi"):
        assert "boat" not in _visible(store, query)
    closed = next(item for item in store.list_sessions() if item.id == session_id)
    assert closed.summary == ""
    active = store.active_session()
    assert active is not None
    assert all("boat" not in text for _, text, _ in store.consolidation_rounds(active.id))
    # Suppression, not deletion: the archive is kept until the user deletes it locally.
    assert any(STORY in item["content"] for item in store.export()["messages"])


def test_a_corrected_concrete_detail_is_retired_and_the_correction_kept(tmp_path) -> None:
    store = _store(tmp_path)
    start = datetime.now(UTC) - timedelta(days=90)
    old = "I moved to Bologna for the new job"
    first = store.start_session(start)
    store.save_turn(first, old, "A big change. How is Bologna treating you?", [], start)
    store.close_session(
        first,
        summary="The user moved to Bologna for a new job.",
        themes=["moving to Bologna"],
        now=start + timedelta(minutes=10),
    )
    assert "bologna" in _visible(store, "moved to Bologna")
    correction = "Actually the move fell through, I am still in Rome"

    async def stream(messages: list[Any], _info: Any):
        if _has_return(messages, "forget_content"):
            yield "Thanks for telling me. So you are still in Rome."
        else:
            yield _tool(
                "forget_content",
                {
                    "request_quote": correction,
                    "content_quotes": [old],
                    "correction": True,
                },
            )

    ChatSession(FunctionModel(stream_function=stream), _pack(), store, "en-US").respond(
        f"{correction}.", now=start + timedelta(days=29)
    )
    active = store.active_session()
    assert active is not None
    store.close_session(active, summary="", now=start + timedelta(days=29, minutes=10))

    for query in ("moved to Bologna", "Bologna new job", "where do I live"):
        assert "bologna" not in _visible(store, query)
    assert "still in rome" in _visible(store, "the move fell through, still in Rome")
    closed = next(item for item in store.list_sessions() if item.id == first.id)
    assert closed.summary == "" and closed.themes == []
    assert any(old in item["content"] for item in store.export()["messages"])


def test_forget_content_archives_claims_built_on_the_quote(tmp_path) -> None:
    when = datetime.now(UTC) - timedelta(days=3)
    store, _ = _story_store(tmp_path, when)
    message_id = store.export()["messages"][0]["id"]
    claim = store.add_user_reports(
        [UserReport(kind=MemoryKind.PATTERN, content=STORY, evidence_quote=STORY)],
        message_id,
        f"Last summer {STORY} and nobody was hurt",
    )[0]
    _forget_turn(store, MemoryMode.STANDARD, "Please forget the boat story.", STORY)
    assert claim.id not in {item.id for item in store.list_claims()}


def test_forget_content_rejects_a_refusal_an_unknown_quote_and_a_fragment(tmp_path) -> None:
    store, _ = _story_store(tmp_path, datetime.now(UTC) - timedelta(days=1))
    session = store.active_session() or store.start_session()
    text = "Do not forget it. Please forget the boat story"
    message_id = store.save_turn(session, text, "Okay.", [])
    with pytest.raises(ValueError, match="negation"):
        store.forget_content([STORY], "forget it", message_id, text)
    with pytest.raises(ValueError, match="earlier user message"):
        store.forget_content(["a story never told here"], "please forget", message_id, text)
    with pytest.raises(ValueError, match="at least"):
        store.forget_content(["the boat"], "please forget", message_id, text)


def test_long_gap_is_measured_from_the_latest_session_not_the_most_relevant(tmp_path) -> None:
    store = _store(tmp_path)
    old = datetime.now(UTC) - timedelta(days=90)
    first = store.start_session(old)
    store.save_turn(first, "Phone calls with my manager scare me", "Tell me more.", [], old)
    store.close_session(first, summary="Work phone calls were hard.", now=old)
    yesterday = datetime.now(UTC) - timedelta(days=1)
    second = store.start_session(yesterday)
    store.save_turn(second, "I baked bread", "Nice.", [], yesterday)
    store.close_session(second, summary="The user baked bread.", now=yesterday)
    captured: list[Any] = []

    async def stream(messages: list[Any], _info: Any):
        captured.extend(messages)
        yield "Good to hear from you."

    ChatSession(FunctionModel(stream_function=stream), _pack(), store, "en-US").respond(
        "I have to call my manager today"
    )
    instructions = "\n".join(
        str(getattr(message, "instructions", "") or "")
        for message in captured
        if isinstance(message, ModelRequest)
    )
    assert "long gap" not in instructions
    envelope = next(
        json.loads(part.content.removeprefix(CASE_CONTEXT_PREAMBLE))
        for message in captured
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part.content, str) and part.content.startswith(CASE_CONTEXT_PREAMBLE)
    )
    assert envelope["latest_session"]["summary"] == "The user baked bread."
    assert envelope["elapsed_since_latest_session"] == "1 day"
    assert envelope["today"] == datetime.now(UTC).date().isoformat()


def test_claims_carry_observation_time_and_only_a_quoted_valid_from(tmp_path) -> None:
    store = _store(tmp_path)
    when = datetime(2026, 5, 4, 10, tzinfo=UTC)
    text = "Since March 2026 I wake at four"
    message_id = store.save_turn(store.start_session(when), text, "That is early.", [], when)
    claim = store.add_user_reports(
        [
            UserReport(
                kind=MemoryKind.PATTERN,
                content="I wake at four",
                evidence_quote="Since March 2026 I wake at four",
                valid_from=TimeExpression(
                    quote="Since March 2026", precision=TimePrecision.MONTH, value="2026-03"
                ),
            )
        ],
        message_id,
        text,
        when,
    )[0]
    assert claim.observed_at == when.isoformat()
    assert claim.valid_from is not None and claim.valid_from.value == "2026-03"
    context = store.retrieve_case_context("I wake at four")
    assert context.user_reports[0].valid_from == claim.valid_from
    assert context.user_reports[0].observed_at == when.isoformat()
    with pytest.raises(ValueError, match="exact span"):
        store.add_user_reports(
            [
                UserReport(
                    kind=MemoryKind.PATTERN,
                    content="I wake at four",
                    evidence_quote="I wake at four",
                    valid_from=TimeExpression(quote="lately", precision=TimePrecision.MONTH),
                )
            ],
            message_id,
            text,
        )
    correction = "Actually I wake at five"
    later = when + timedelta(days=2)
    second = store.save_turn(store.start_session(later), correction, "Thanks.", [], later)
    corrected = store.correct_claim(
        ClaimCorrection(
            memory_id=claim.id,
            correction_quote=correction,
            replacement_quote="I wake at five",
        ),
        second,
        correction,
    )
    assert corrected.valid_from is None
    assert corrected.observed_at == later.isoformat()


@pytest.mark.parametrize(
    ("quote", "precision", "value"),
    [
        ("last spring", TimePrecision.SEASON, "2026-03-21"),
        ("in 2024", TimePrecision.YEAR, "2025"),
        ("on 2026-02-30", TimePrecision.DAY, "2026-02-30"),
    ],
)
def test_time_value_cannot_exceed_or_contradict_its_expression(
    quote: str, precision: TimePrecision, value: str
) -> None:
    with pytest.raises(ValidationError):
        TimeExpression(quote=quote, precision=precision, value=value)


def _risk_session(store: MemoryStore, when: datetime) -> str:
    text = "I thought about stepping off the bridge on Friday"
    session = store.start_session(when)
    message_id = store.save_turn(session, text, "I am glad you told me.", [], when)
    store.add_user_reports(
        [UserReport(kind=MemoryKind.PATTERN, content=text, evidence_quote=text)],
        message_id,
        text,
        when,
    )
    store.close_session(
        session,
        summary="Safety came up.",
        risk_notes=["stepping off the bridge on Friday; agreed to call a friend"],
        now=when,
    )
    return session.id


def _risk_notes(store: MemoryStore, session_id: str) -> list[str]:
    return next(item.risk_notes for item in store.list_sessions() if item.id == session_id)


def test_risk_notes_reach_the_envelope_and_follow_correction(tmp_path) -> None:
    store = _store(tmp_path)
    session_id = _risk_session(store, datetime.now(UTC) - timedelta(days=1))
    context = store.retrieve_case_context("hi")
    assert context.latest_session is not None
    assert context.latest_session.risk_notes
    claim = store.list_claims()[0]
    correction = "No, it was the river path, not the bridge"
    message_id = store.save_turn(store.start_session(), correction, "Thanks.", [])
    store.correct_claim(
        ClaimCorrection(memory_id=claim.id, correction_quote=correction),
        message_id,
        correction,
    )
    assert _risk_notes(store, session_id) == []


def test_risk_notes_follow_forgetting(tmp_path) -> None:
    store = _store(tmp_path)
    session_id = _risk_session(store, datetime.now(UTC) - timedelta(days=1))
    store.forget_claim(store.list_claims()[0].id)
    assert _risk_notes(store, session_id) == []


def test_risk_notes_follow_retention(tmp_path) -> None:
    store = _store(tmp_path)
    session_id = _risk_session(store, datetime.now(UTC) - timedelta(days=40))
    store.apply_retention(RetentionPolicy(session_summary_days=30))
    assert _risk_notes(store, session_id) == []


def test_consolidation_covers_the_whole_session_in_dated_parts(tmp_path) -> None:
    store = _store(tmp_path)
    start = datetime(2026, 9, 1, 9, tzinfo=UTC)
    session = store.start_session(start)
    store.save_turn(session, "The opening topic was the boat", "Go on.", [], start)
    padding = "x" * 1_000
    for index in range(40):
        store.save_turn(
            session, f"{padding} {index}", "ok", [], start + timedelta(minutes=index + 1)
        )
    prompts: list[str] = []
    case_data: list[dict[str, Any]] = []

    async def stream(messages: list[Any], _info: Any):
        for message in messages:
            for part in message.parts:
                content = getattr(part, "content", None)
                if not isinstance(content, str):
                    continue
                if content.startswith(CASE_CONTEXT_PREAMBLE):
                    case_data.append(json.loads(content.removeprefix(CASE_CONTEXT_PREAMBLE)))
                else:
                    prompts.append(content)
        yield _tool(
            "final_result",
            {"summary": f"Part {len(prompts)}", "risk_notes": ["none discussed"]},
        )

    chat = ChatSession(FunctionModel(stream_function=stream), _pack(), store, "en-US")
    closed = chat.end(start + timedelta(hours=2))
    assert closed is not None
    assert len(prompts) >= 2
    assert "The opening topic was the boat" in prompts[0]
    assert "[2026-09-01 09:00 UTC]" in prompts[0]
    assert "reflection_so_far" not in case_data[0]
    assert case_data[1]["reflection_so_far"]["summary"] == "Part 1"
    assert closed.summary == f"Part {len(prompts)}"
    assert closed.risk_notes == ["none discussed"]


def _free_keyed_objects(schema: Any) -> list[Any]:
    if isinstance(schema, dict):
        found = [schema] if isinstance(schema.get("additionalProperties"), dict) else []
        return found + [item for value in schema.values() for item in _free_keyed_objects(value)]
    if isinstance(schema, list):
        return [item for value in schema for item in _free_keyed_objects(value)]
    return []


def test_reflection_schema_has_no_free_keyed_object() -> None:
    # Strict structured output cannot express one and silently returns it empty.
    assert _free_keyed_objects(SessionReflection.model_json_schema()) == []


def test_consolidation_links_and_unlinks_claims_through_listed_entries(tmp_path) -> None:
    store = _store(tmp_path)
    session = store.start_session()
    text = "Phone calls at work make my chest tight"
    message_id = store.save_turn(session, text, "That sounds hard.", [])
    claim = store.add_user_reports(
        [UserReport(kind=MemoryKind.PATTERN, content=text, evidence_quote=text)],
        message_id,
        text,
    )[0]
    store.save_formulation_links({"meanings_and_thoughts": [claim.id]})

    async def stream(_messages: list[Any], _info: Any):
        yield _tool(
            "final_result",
            {
                "summary": "Work calls came up.",
                "formulation_links": [
                    {"field": "situations_and_triggers", "claim_ids": [claim.id]},
                    {"field": "presenting_concerns", "claim_ids": [claim.id]},
                ],
                "formulation_unlinks": [
                    {"field": "meanings_and_thoughts", "claim_ids": [claim.id]}
                ],
            },
        )

    chat = ChatSession(FunctionModel(stream_function=stream), _pack(), store, "en-US")
    chat.end()

    formulation = store.load_formulation()
    assert formulation.evidence["situations_and_triggers"] == [claim.id]
    assert formulation.evidence["presenting_concerns"] == [claim.id]
    assert claim.id not in formulation.evidence.get("meanings_and_thoughts", [])


def test_reflection_rejects_an_unknown_field_and_more_than_five_claims() -> None:
    with pytest.raises(ValidationError, match="Unknown formulation field"):
        SessionReflection.model_validate(
            {"summary": "s", "formulation_links": [{"field": "mood", "claim_ids": ["a"]}]}
        )
    with pytest.raises(ValidationError, match="At most five"):
        SessionReflection.model_validate(
            {
                "summary": "s",
                "formulation_links": [
                    {"field": "exceptions", "claim_ids": ["a", "b", "c"]},
                    {"field": "exceptions", "claim_ids": ["d", "e", "f"]},
                ],
            }
        )


def test_transcript_chunks_keep_whole_rounds_and_a_bounded_count() -> None:
    rounds = [("2026-01-01T00:00:00+00:00", "u" * 5_000, "a" * 5_000)] * 100
    chunks = _transcript_chunks(rounds)
    assert len(chunks) <= 8
    assert all(chunk.count("user:") == chunk.count("assistant:") for chunk in chunks)
    assert sum(chunk.count("user:") for chunk in chunks) == 100
    small = _transcript_chunks([("2026-01-01T00:00:00+00:00", "hi", "hello")])
    assert len(small) == 1 and len(small[0]) < CONSOLIDATION_CHUNK_CHARS


def test_forgetting_in_the_open_session_withholds_its_reflection(tmp_path) -> None:
    store = _store(tmp_path)
    session = store.start_session()
    store.save_turn(session, f"Last summer {STORY}", "That sounds frightening.", [])
    # Paraphrases the story without three quarters of its words, so no wording matches it.
    store.save_turn(session, "The family holiday went badly", "What happened?", [])
    calls: list[int] = []

    async def stream(messages: list[Any], info: Any):
        if info.output_tools:
            calls.append(1)
            yield _tool("final_result", {"summary": "A family holiday went badly."})
        elif _has_return(messages, "forget_content"):
            yield "Done."
        else:
            yield _tool(
                "forget_content", {"request_quote": "please forget", "content_quotes": [STORY]}
            )

    chat = ChatSession(FunctionModel(stream_function=stream), _pack(), store, "en-US")
    chat.respond("Please forget the boat story.")
    closed = chat.end()
    assert closed is not None and closed.summary == "" and calls == []
    assert store.retrieve_case_context("hi").latest_session.summary == ""  # type: ignore[union-attr]


def test_correction_clears_the_reflection_of_sessions_holding_the_old_wording(tmp_path) -> None:
    store = _store(tmp_path)
    old = "I drink coffee at midnight every day"
    first_session = store.start_session(datetime.now(UTC) - timedelta(days=2))
    first = store.save_turn(first_session, old, "Noted.", [])
    claim = store.add_user_reports(
        [UserReport(kind=MemoryKind.PATTERN, content=old, evidence_quote=old)], first, old
    )[0]
    store.close_session(first_session, summary="Late caffeine is a habit.", themes=["caffeine"])
    correction = "No, I only drink tea"
    second = store.save_turn(store.start_session(), correction, "Thanks.", [])
    store.correct_claim(
        ClaimCorrection(
            memory_id=claim.id, correction_quote=correction, replacement_quote="I only drink tea"
        ),
        second,
        correction,
    )
    closed = next(item for item in store.list_sessions() if item.id == first_session.id)
    assert closed.summary == "" and closed.themes == []


MESSAGE_TIME = datetime(2026, 10, 16, 12, tzinfo=UTC)


@pytest.mark.parametrize(
    ("quote", "precision", "value", "problem"),
    [
        ("lately", TimePrecision.MONTH, None, "names no date"),
        ("last spring", TimePrecision.DAY, None, "finer than the quote"),
        ("last spring", TimePrecision.SEASON, "2019-spring", "message date"),
        ("last spring", TimePrecision.SEASON, "2026-summer", "season"),
        ("in March", TimePrecision.MONTH, "2026-04", "month"),
        ("yesterday", TimePrecision.DAY, "2026-10-10", "message date"),
        ("in December", TimePrecision.MONTH, "2026-12", "after the message"),
        ("two years ago", TimePrecision.YEAR, "2023", "names no date"),
        ("2 years ago", TimePrecision.YEAR, "2023", "message date"),
    ],
)
def test_time_expression_cannot_claim_more_than_its_quote(
    quote: str, precision: TimePrecision, value: str | None, problem: str
) -> None:
    expression = TimeExpression(quote=quote, precision=precision, value=value)
    found = time_expression_problem(expression, f"It started {quote}.", MESSAGE_TIME)
    assert found is not None and problem in found


@pytest.mark.parametrize(
    ("quote", "precision", "value"),
    [
        ("last spring", TimePrecision.SEASON, "2026-spring"),
        ("last spring", TimePrecision.YEAR, None),
        ("in March", TimePrecision.MONTH, "2026-03"),
        ("a marzo", TimePrecision.MONTH, "2025-03"),
        ("yesterday", TimePrecision.DAY, "2026-10-15"),
        ("since 2019", TimePrecision.YEAR, "2019"),
        ("2 years ago", TimePrecision.YEAR, "2024"),
        ("l'estate scorsa", TimePrecision.SEASON, "2026-summer"),
    ],
)
def test_time_expression_resolves_only_what_it_says(
    quote: str, precision: TimePrecision, value: str | None
) -> None:
    expression = TimeExpression(quote=quote, precision=precision, value=value)
    assert time_expression_problem(expression, f"It started {quote}.", MESSAGE_TIME) is None


def test_record_user_reports_retries_an_unusable_time_instead_of_losing_the_turn(
    tmp_path,
) -> None:
    text = "Lately I wake at four"
    attempts: list[dict[str, Any]] = []

    async def stream(messages: list[Any], _info: Any):
        if _has_return(messages, "record_user_reports"):
            yield "Noted."
            return
        report: dict[str, Any] = {
            "kind": "pattern",
            "content": "I wake at four",
            "evidence_quote": "Lately I wake at four",
        }
        if not attempts:
            report["valid_from"] = {"quote": "Lately", "precision": "month"}
        attempts.append(report)
        yield _tool("record_user_reports", {"reports": [report]})

    store = _store(tmp_path)
    ChatSession(FunctionModel(stream_function=stream), _pack(), store, "en-US").respond(text)
    assert len(attempts) == 2
    [claim] = store.list_claims()
    assert claim.content == "I wake at four" and claim.valid_from is None


def test_a_rolled_back_round_is_never_served_from_the_cache(tmp_path) -> None:
    store = _store(tmp_path)
    session = store.start_session()
    with pytest.raises(RuntimeError), store.transaction():
        store.save_turn(session, "I sleep in the boat at night", "Rolled back.", [])
        store.retrieve_case_context("boat at night")
        raise RuntimeError("abort")
    store.save_turn(session, "I sleep badly at night", "Since when?", [])
    excerpt = store.retrieve_case_context("sleep at night").relevant_excerpts[0]
    assert excerpt.quote == "I sleep badly at night"


def test_process_memory_stays_bounded_and_vectors_update_in_place(tmp_path) -> None:
    store = _store(tmp_path)
    session = store.start_session()
    with store.transaction():
        ids = [
            store.save_turn(session, f"night {index} sleep note", "ok", [])
            for index in range(ROUND_TEXT_CACHE_SIZE + 200)
        ]
    for _ in range(len(ids) // MAX_ROUND_EMBEDDINGS_PER_RETRIEVAL + 1):
        store.retrieve_case_context("sleep at night")
    table = store._vector_tables["round"]
    assert len(table.ids) == len(ids)
    matrix = table.matrix
    assert len(store._round_cache) <= ROUND_TEXT_CACHE_SIZE
    store._suppress_rounds({ids[0]})
    store.retrieve_case_context("sleep at night")
    assert str(ids[0]) not in table.rows and len(table.ids) == len(ids) - 1
    # The suppressed row was swapped out of the same matrix, not rebuilt from scratch.
    assert table.matrix is matrix


def test_a_correction_retires_supporting_quotes_that_differ_only_in_case(tmp_path) -> None:
    store = _store(tmp_path)
    session = store.start_session()
    first_text = "I wake at four most nights"
    first = store.save_turn(session, first_text, "Noted.", [])
    claim = store.add_user_reports(
        [UserReport(kind=MemoryKind.PATTERN, content=first_text, evidence_quote=first_text)],
        first,
        first_text,
    )[0]
    again = "i wake at four most nights, again"
    second = store.save_turn(session, again, "Noted.", [])
    quote = "i wake at four most nights"
    [merged] = store.add_user_reports(
        [UserReport(kind=MemoryKind.PATTERN, content=quote, evidence_quote=quote)], second, again
    )
    assert merged.id == claim.id
    correction = "No, these days I sleep through the night"
    third = store.save_turn(session, correction, "Thanks.", [])
    store.correct_claim(
        ClaimCorrection(
            memory_id=claim.id,
            correction_quote=correction,
            replacement_quote="these days I sleep through the night",
        ),
        third,
        correction,
    )
    context = store.retrieve_case_context("sleep through the night")
    assert context.user_reports, "the corrected claim is still relevant"
    assert "four" not in context.model_dump_json().casefold()


def _choice_and_preference_store(tmp_path) -> tuple[MemoryStore, int]:
    store = _store(tmp_path)
    session = store.start_session(datetime.now(UTC) - timedelta(days=2))
    choice = "I want to tell my sister Anna about the abortion"
    choice_id = store.save_turn(session, choice, "That matters.", [])
    store.record_support_choice(choice, choice, choice_id, choice)
    preference = "please do not mention the abortion again unless I do"
    preference_id = store.save_turn(session, preference, "Understood.", [])
    store.record_process_preference(preference, preference, preference_id, preference)
    return store, choice_id


def test_forget_content_reaches_support_choices_and_process_preferences(tmp_path) -> None:
    store, _ = _choice_and_preference_store(tmp_path)
    session = store.active_session() or store.start_session()
    request = "Please forget what I said about the abortion"
    request_id = store.save_turn(session, request, "Done.", [])
    store.forget_content(
        ["tell my sister Anna about the abortion", "do not mention the abortion"],
        "Please forget",
        request_id,
        request,
    )
    assert store.list_support_choices() == []
    assert store.list_process_preferences() == []
    assert "abortion" not in _visible(store, "my sister Anna and the abortion")
    with store._connect() as database:
        kinds = {row[0] for row in database.execute("SELECT entity_type FROM semantic_index")}
    assert not kinds & {"support", "preference"}


def test_forgetting_a_claim_reaches_a_support_choice_carrying_its_wording(tmp_path) -> None:
    store, choice_id = _choice_and_preference_store(tmp_path)
    text = "I want to tell my sister Anna about the abortion"
    claim = store.add_user_reports(
        [UserReport(kind=MemoryKind.PREFERENCE, content=text, evidence_quote=text)],
        choice_id,
        text,
    )[0]
    store.forget_claim(claim.id)
    assert store.list_support_choices() == []
    assert "anna" not in _visible(store, "my sister Anna")


def test_forgetting_drops_index_rows_of_every_record_it_rewrites(tmp_path) -> None:
    when = datetime.now(UTC) - timedelta(days=5)
    store, _ = _story_store(tmp_path, when)
    # A later session whose rounds never repeat the story, but whose summary does; one more
    # follows it, because the most recent closed session is not indexed.
    later = store.start_session(when + timedelta(days=1))
    later_round = store.save_turn(later, "Work was fine", "Good.", [], when + timedelta(days=1))
    store.close_session(
        later, summary=f"Recalled that {STORY}.", now=when + timedelta(days=1, minutes=5)
    )
    last = store.start_session(when + timedelta(days=2))
    store.save_turn(last, "Quiet day", "Glad to hear.", [], when + timedelta(days=2))
    store.close_session(last, summary="A quiet day.", now=when + timedelta(days=2, minutes=5))
    record = store.create_intervention(
        skill="take-a-small-step",
        description=f"Write down how {STORY}",
        state=InterventionState.OFFERED,
        linked_claim_ids=[],
        evidence_message_id=later_round,
    )
    store.retrieve_case_context("the boat at the lake")
    assert {("intervention", record.id), ("session", later.id)} <= _indexed(store)

    session = store.active_session() or store.start_session()
    request = "Please forget the boat story"
    request_id = store.save_turn(session, request, "Done.", [])
    store.forget_content([STORY], "Please forget", request_id, request)
    indexed = _indexed(store)
    assert ("intervention", record.id) not in indexed
    assert ("session", later.id) not in indexed


def _indexed(store: MemoryStore) -> set[tuple[str, str]]:
    with store._connect() as database:
        rows = database.execute("SELECT entity_type, entity_id FROM semantic_index").fetchall()
    return {(row[0], row[1]) for row in rows}


def _corrected_claim(store: MemoryStore) -> tuple[MemoryItem, int]:
    session = store.start_session()
    old = "I drink coffee at midnight every day"
    first = store.save_turn(session, old, "Noted.", [])
    claim = store.add_user_reports(
        [UserReport(kind=MemoryKind.PATTERN, content=old, evidence_quote=old)], first, old
    )[0]
    return claim, first


def _correct(store: MemoryStore, claim_id: str) -> None:
    correction = "No, these days I only drink tea"
    message_id = store.save_turn(store.start_session(), correction, "Thanks.", [])
    store.correct_claim(
        ClaimCorrection(
            memory_id=claim_id,
            correction_quote=correction,
            replacement_quote="these days I only drink tea",
        ),
        message_id,
        correction,
    )


def test_a_hypothesis_linked_after_a_correction_copies_no_old_quote(tmp_path) -> None:
    store = _store(tmp_path)
    claim, first = _corrected_claim(store)
    _correct(store, claim.id)
    corrected = next(item for item in store.list_claims() if item.id == claim.id)
    text = "I sleep badly on the nights I drink anything late"
    message_id = store.save_turn(store.start_session(), text, "Noted.", [])
    hypothesis = store.add_hypothesis(
        "Drinks may be tied to sleep",
        linked_claim_ids=[claim.id],
        evidence_message_ids=[first, *(ref.message_id for ref in corrected.evidence)],
        evidence_message_id=message_id,
        evidence_quote=text,
        evidence_text=text,
    )
    assert all("coffee" not in (ref.quote or "") for ref in hypothesis.evidence)
    assert "coffee" not in _visible(store, "drinks and sleep tea")


def test_a_hypothesis_linked_before_a_correction_stops_showing_the_old_quote(tmp_path) -> None:
    store = _store(tmp_path)
    claim, first = _corrected_claim(store)
    store.add_hypothesis(
        "Drinks may be tied to sleep", linked_claim_ids=[claim.id], evidence_message_ids=[first]
    )
    _correct(store, claim.id)
    assert "coffee" not in _visible(store, "drinks and sleep tea")


def test_rounds_use_their_own_lower_semantic_floor() -> None:
    from filo.memory import MIN_ROUND_RELEVANCE, MIN_SEMANTIC_RELEVANCE, _is_relevant

    assert MIN_ROUND_RELEVANCE < MIN_SEMANTIC_RELEVANCE
    assert not _is_relevant(0, 0.37)
    assert _is_relevant(0, 0.37, MIN_ROUND_RELEVANCE)


def test_float16_and_legacy_float32_vectors_coexist_accurately(tmp_path) -> None:
    import numpy as np

    class UnitEmbedder:
        def __init__(self) -> None:
            self.documents = 0

        def embed_documents_sync(self, docs: list[str]) -> SimpleNamespace:
            self.documents += len(docs)
            return SimpleNamespace(embeddings=[[0.6, 0.8, 0.0, 0.0] for _ in docs])

        def embed_query_sync(self, _query: str) -> SimpleNamespace:
            return SimpleNamespace(embeddings=[[0.6, 0.8, 0.0, 0.0]])

    embedder = UnitEmbedder()
    store = _store(tmp_path, embedder)
    session = store.start_session()
    r1 = store.save_turn(session, "Alpha sleep routine note", "Ok.", [])
    r2 = store.save_turn(session, "Beta sleep routine note", "Ok.", [])
    store.retrieve_case_context("sleep routine")
    assert embedder.documents == 2

    # Rewrite r1 as legacy packed float32 (<f4) under valid filo-2 AAD; keep r2 as float16 (<f2).
    f32_bytes = np.asarray([0.6, 0.8, 0.0, 0.0], dtype="<f4").tobytes()
    with store._connect() as database:
        database.execute(
            "UPDATE semantic_index SET payload = ? WHERE entity_type = 'round' AND entity_id = ?",
            (store._encrypt(f32_bytes, aad=_aad("semantic_index", "round", str(r1))), str(r1)),
        )

    reopened = _store(tmp_path, embedder)
    context = reopened.retrieve_case_context("sleep routine")
    assert embedder.documents == 2  # both decoded cleanly without re-embedding
    by_id = {item.message_id: item.semantic_relevance for item in context.relevant_excerpts}
    assert by_id[r1] is not None and by_id[r2] is not None
    assert abs(by_id[r1] - by_id[r2]) < 1e-3


def test_query_vector_lru_cache_evicts_after_32_entries(tmp_path) -> None:
    embedder = CountingEmbedder()
    store = _store(tmp_path, embedder)
    store.retrieve_case_context("  Sleep  TONIGHT ")
    store.retrieve_case_context("sleep tonight")
    assert len(embedder.queries) == 1
    for index in range(32):
        store.retrieve_case_context(f"distinct query {index}")
    assert len(embedder.queries) == 33
    # The very first entry was evicted when the 33rd unique query entered the 32-entry LRU.
    store.retrieve_case_context("sleep tonight")
    assert len(embedder.queries) == 34
    store.close()
    assert len(store._query_vector_cache) == 0


def test_bm25_keeps_short_content_words_stops_claim_flooding_and_abstains(tmp_path) -> None:
    assert {"dad", "mom", "job", "age", "ore", "zio"} <= _tokens(
        "My dad and mom talked about his job, age, ore, and zio with that sono della"
    )
    assert not ({"with", "that", "sono", "della"} & _tokens("with that sono della"))

    store = MemoryStore(tmp_path)
    session = store.start_session()
    topics = (
        "spreadsheets",
        "commute",
        "deadlines",
        "emails",
        "meetings",
        "reviews",
        "budget",
        "schedule",
        "slides",
        "reports",
        "handover",
        "planning",
        "invoices",
        "tickets",
        "onboarding",
        "notes",
        "sprint",
        "feedback",
        "clients",
        "projects",
    )
    for topic in topics:
        text = f"Everyday work pressure around {topic} drains energy"
        mid = store.save_turn(session, text, "Noted.", [])
        store.add_user_reports(
            [UserReport(kind=MemoryKind.PATTERN, content=text, evidence_quote=text)], mid, text
        )
    rare_text = "Calogero promised to return the studio keys"
    rare_id = store.save_turn(session, rare_text, "Noted.", [])
    rare_claim = store.add_user_reports(
        [UserReport(kind=MemoryKind.PATTERN, content=rare_text, evidence_quote=rare_text)],
        rare_id,
        rare_text,
    )[0]

    # Single common word + stopwords must NOT flood the envelope with all 20 claims.
    common_ctx = store.retrieve_case_context("something with that work")
    assert common_ctx.user_reports == []

    # Rare proper noun single-entity query MUST still surface the exact match.
    rare_ctx = store.retrieve_case_context("What about Calogero?")
    assert [item.id for item in rare_ctx.user_reports] == [rare_claim.id]

    # Off-topic / false-premise query abstains completely.
    off_topic = store.retrieve_case_context("astronaut submarine volcano")
    assert off_topic.user_reports == []
    assert off_topic.relevant_excerpts == []


def test_in_ram_bm25_finds_rare_entity_beyond_200_rounds(tmp_path) -> None:
    store = MemoryStore(tmp_path)
    start = datetime(2025, 1, 1, 10, tzinfo=UTC)
    session = store.start_session(start)
    with store.transaction():
        target_id = store.save_turn(
            session,
            "I drafted the lettera di dimissioni for Fernhill",
            "How did that feel?",
            [],
            start,
        )
        for index in range(250):
            store.save_turn(
                session,
                f"ordinary quiet afternoon walk {index}",
                "Sounds calm.",
                [],
                start + timedelta(minutes=index + 1),
            )
    context = store.retrieve_case_context("lettera di dimissioni Fernhill")
    assert context.relevant_excerpts
    assert context.relevant_excerpts[0].message_id == target_id
    # Confirm no plaintext token table was persisted to SQLite.
    assert b"Fernhill" not in store.database_path.read_bytes()


def test_mmr_and_soft_per_session_cap_spread_excerpts_across_sessions(tmp_path) -> None:
    store = _store(tmp_path)
    start = datetime(2025, 6, 1, 9, tzinfo=UTC)
    verbose = store.start_session(start)
    for index in range(8):
        store.save_turn(
            verbose,
            f"Verbose phone call worry number {index} with my manager",
            "Tell me more.",
            [],
            start + timedelta(minutes=index),
        )
    store.close_session(
        verbose, summary="Verbose session on phone calls.", themes=["phone calls"], now=start
    )

    other_ids: list[str] = []
    for s_idx in range(1, 7):
        when = start + timedelta(days=s_idx * 5)
        sess = store.start_session(when)
        store.save_turn(
            sess,
            f"Another phone call milestone {s_idx} at work",
            "Noted.",
            [],
            when,
        )
        store.close_session(
            sess,
            summary=f"Session {s_idx} about phone call progress.",
            themes=["phone calls"],
            now=when + timedelta(minutes=10),
        )
        other_ids.append(sess.id)

    # Latest unrelated session so all 7 phone-call sessions are eligible in relevant_sessions.
    tail_time = start + timedelta(days=45)
    tail = store.start_session(tail_time)
    store.save_turn(tail, "Baked sourdough bread", "Nice.", [], tail_time)
    store.close_session(tail, summary="Baked bread.", now=tail_time)

    ctx = store.retrieve_case_context("phone call manager", now=start + timedelta(days=50))
    assert len(ctx.relevant_excerpts) == 8
    assert len(ctx.relevant_sessions) == 5
    # Soft per-session cap keeps the verbose session to at most 2 slots while other sessions exist.
    verbose_quotes = [
        item for item in ctx.relevant_excerpts if item.quote.startswith("Verbose phone call")
    ]
    assert len(verbose_quotes) <= 2

    broad_ctx = store.retrieve_case_context(
        "phone call manager", broad=True, now=start + timedelta(days=50)
    )
    assert len(broad_ctx.relevant_excerpts) == 12
    assert len(broad_ctx.relevant_sessions) == 7  # all 7 phone-call sessions (up to 8)


def test_retrieve_case_context_temporal_bounds_and_session_drilldown(tmp_path) -> None:
    store = _store(tmp_path)
    jan_time = datetime(2026, 1, 15, 10, tzinfo=UTC)
    may_time = datetime(2026, 5, 15, 10, tzinfo=UTC)
    sep_time = datetime(2026, 9, 15, 10, tzinfo=UTC)

    jan = store.start_session(jan_time)
    jan_r1 = store.save_turn(
        jan, "January snowstorm delayed the bus", "Rough commute.", [], jan_time
    )
    jan_r2 = store.save_turn(
        jan,
        "January secret boat crash with my brother at the lake",
        "Scary.",
        [],
        jan_time + timedelta(minutes=5),
    )
    store.close_session(jan, summary="January commute and trip.", now=jan_time + timedelta(hours=1))

    may = store.start_session(may_time)
    may_r1 = store.save_turn(may, "May garden project started well", "Nice.", [], may_time)
    store.close_session(may, summary="May garden work.", now=may_time + timedelta(hours=1))

    sep = store.start_session(sep_time)
    store.save_turn(sep, "September autumn leaves", "Pretty.", [], sep_time)
    store.close_session(sep, summary="September autumn.", now=sep_time + timedelta(hours=1))

    may_ctx = store.retrieve_case_context(
        "what happened in May",
        since="2026-05-01",
        until="2026-05-31",
        now=sep_time + timedelta(days=1),
    )
    assert [item.message_id for item in may_ctx.relevant_excerpts] == [may_r1]
    assert [item.id for item in may_ctx.relevant_sessions] == [may.id]

    # Forget jan_r2, then drill into jan by session_id: only non-excluded jan_r1 returns.
    req_sess = store.start_session(sep_time + timedelta(days=2))
    req_id = store.save_turn(
        req_sess, "Please forget the boat crash", "Done.", [], sep_time + timedelta(days=2)
    )
    store.forget_content(
        ["secret boat crash with my brother"],
        "Please forget",
        req_id,
        "Please forget the boat crash",
        round_ids=[jan_r2],
    )
    drill = store.retrieve_case_context("january", session_id=jan.id)
    assert [item.message_id for item in drill.relevant_excerpts] == [jan_r1]


def test_forget_content_v2_topic_terms_preview_and_semantic_anchor_suppression(tmp_path) -> None:
    class SynonymEmbedder:
        """Maps 'gravidanza' and 'incinta' onto the same axis (0 lexical overlap, cosine=1.0)."""

        def _vec(self, text: str) -> list[float]:
            folded = text.casefold()
            if any(word in folded for word in ("gravidanza", "incinta", "aspetta un bambino")):
                return [1.0, 0.0, 0.0, 0.0]
            if "imogen" in folded:
                return [0.0, 1.0, 0.0, 0.0]
            return [0.0, 0.0, 1.0, 0.0]

        def embed_documents_sync(self, docs: list[str]) -> SimpleNamespace:
            return SimpleNamespace(embeddings=[self._vec(doc) for doc in docs])

        def embed_query_sync(self, query: str) -> SimpleNamespace:
            return SimpleNamespace(embeddings=[self._vec(query)])

    store = _store(tmp_path, SynonymEmbedder())
    t0 = datetime(2026, 3, 1, 10, tzinfo=UTC)

    # Multi-session entity ("Imogen") + synonym story ("incinta") + unrelated story.
    s1 = store.start_session(t0)
    store.save_turn(
        s1, "Imogen works in commercial property law and earns more", "I hear that.", [], t0
    )
    store.save_turn(
        s1,
        "Mia sorella mi ha detto che era incinta ieri",
        "Come hai reagito?",
        [],
        t0 + timedelta(minutes=5),
    )
    store.close_session(
        s1, summary="Spoke about Imogen and family news.", now=t0 + timedelta(hours=1)
    )

    s2 = store.start_session(t0 + timedelta(days=10))
    store.save_turn(
        s2,
        "Imogen brought a cake to the coast trip",
        "Sounds memorable.",
        [],
        t0 + timedelta(days=10),
    )
    store.save_turn(
        s2,
        "I enjoyed painting watercolors on Sunday",
        "Nice.",
        [],
        t0 + timedelta(days=10, minutes=5),
    )
    store.close_session(
        s2, summary="Coast trip with Imogen and painting.", now=t0 + timedelta(days=10, hours=1)
    )

    # Preview without mutating.
    preview = store.preview_forget_matches(topic_terms=["Imogen"])
    assert preview["matching_rounds"] == 2
    assert preview["matching_sessions"] == 2
    assert "imogen" in _visible(store, "Imogen")

    # Forget Imogen by topic_term across all sessions.
    s3 = store.start_session(t0 + timedelta(days=20))
    req1 = "Please forget everything about Imogen"
    req1_id = store.save_turn(s3, req1, "Done.", [], t0 + timedelta(days=20))
    result1 = store.forget_content([], "Please forget", req1_id, req1, topic_terms=["Imogen"])
    assert result1["matching_rounds"] == 3  # both Imogen rounds + request round
    assert "imogen" not in _visible(store, "Imogen commercial property law")
    assert "imogen" not in _visible(store, "coast trip cake")

    # Synonym forget: user asks to forget "gravidanza" while S1 used "incinta" (0 lexical overlap).
    req2 = "Per favore dimentica quello che ho detto sulla gravidanza"
    req2_id = store.save_turn(s3, req2, "Fatto.", [], t0 + timedelta(days=20, minutes=5))
    store.forget_content([], "Per favore dimentica", req2_id, req2, topic_terms=["gravidanza"])
    assert "incinta" not in _visible(store, "mia sorella incinta gravidanza")

    # Unrelated topic ("watercolors") remains untouched and retrievable.
    assert "watercolors" in _visible(store, "painting watercolors Sunday")

    # delete_all wipes encrypted forgotten_topics tombstones completely.
    assert store._load_forgotten_topics().terms
    store.delete_all()
    assert store._load_forgotten_topics().terms == []
    assert store._load_forgotten_topics().anchors == {}


def test_bm25_passes_recurring_topics_small_corpora_rare_tokens_and_named_tokens(
    tmp_path,
) -> None:
    # Sentence-initial capitalized words are not entities unless they also appear mid-sentence,
    # except bare single-word entity queries (e.g., "Marco").
    assert _named_tokens("Today I felt anxious") == set()
    assert _named_tokens("Today") == set()
    assert _named_tokens("Yesterday was rough. Actually, I slept poorly.") == set()
    assert _named_tokens("Oggi ho dormito poco. Sento molta ansia.") == set()
    assert _named_tokens("Today I met Marco") == {"marco"}
    assert _named_tokens("Marco called. I told Marco no.") == {"marco"}
    assert _named_tokens("What about Marco?") == {"marco"}
    assert _named_tokens("Marco") == {"marco"}
    assert _named_tokens("Marco?") == {"marco"}

    # Sentence-initial proper names must still keep distinct claims separate (no silent merge).
    names_store = MemoryStore(tmp_path / "distinct-names")
    sn = names_store.start_session()
    m_marta = names_store.save_turn(sn, "Marta helps me when I panic", "Noted.", [])
    names_store.add_user_reports(
        [
            UserReport(
                kind=MemoryKind.PATTERN,
                content="Marta helps me when I panic",
                evidence_quote="Marta helps me when I panic",
            )
        ],
        m_marta,
        "Marta helps me when I panic",
    )
    m_sara = names_store.save_turn(sn, "Sara helps me when I panic", "Noted.", [])
    names_store.add_user_reports(
        [
            UserReport(
                kind=MemoryKind.PATTERN,
                content="Sara helps me when I panic",
                evidence_quote="Sara helps me when I panic",
            )
        ],
        m_sara,
        "Sara helps me when I panic",
    )
    active_contents = {item.content for item in names_store.list_claims()}
    assert active_contents == {"Marta helps me when I panic", "Sara helps me when I panic"}
    from filo.memory import _claims_conflict

    assert _claims_conflict(
        "Marco ignores my messages at night",
        "Luca ignores my messages at night",
    )

    # Bare single-name query ("Marco") retrieves matching rounds at N=1, N=3, N=10.
    for total_rounds in (1, 3, 10):
        bare_store = MemoryStore(tmp_path / f"bare-{total_rounds}")
        sb = bare_store.start_session()
        bare_store.save_turn(sb, "I talked with Marco after lunch", "How was it?", [])
        for idx in range(1, total_rounds):
            bare_store.save_turn(sb, f"Quiet gardening walk number {idx}", "Nice.", [])
        bare_ctx = bare_store.retrieve_case_context("Marco")
        assert len(bare_ctx.relevant_excerpts) == 1
        assert "Marco" in bare_ctx.relevant_excerpts[0].quote

    # Multi-term exact matches pass for recurring primary topics even when df >= 55% of N.
    for total, matching in ((2, 2), (3, 3), (5, 4), (10, 6), (20, 12)):
        docs = {
            i: _token_list(
                f"sleep anxiety episode {i}" if i < matching else f"gardening walk notes {i}"
            )
            for i in range(total)
        }
        scores, matched, dfs, n = _bm25_scores("sleep anxiety", docs)
        passed = [
            doc_id
            for doc_id in docs
            if _bm25_passes(scores.get(doc_id, 0.0), matched.get(doc_id, set()), dfs, n, set())
        ]
        assert len(passed) == matching

    # Single-entity query passes at N=1, df=1.
    single_store = MemoryStore(tmp_path / "single")
    s0 = single_store.start_session()
    m0 = single_store.save_turn(s0, "I talked with Marco after lunch", "How was it?", [])
    single_store.add_user_reports(
        [
            UserReport(
                kind=MemoryKind.PATTERN,
                content="I talked with Marco after lunch",
                evidence_quote="I talked with Marco after lunch",
            )
        ],
        m0,
        "I talked with Marco after lunch",
    )
    single_ctx = single_store.retrieve_case_context("What about Marco?")
    assert len(single_ctx.user_reports) == 1
    assert len(single_ctx.relevant_excerpts) == 1

    # Rare non-entity token passes in small/medium corpora N=5..10 (no longer dead range).
    med_store = MemoryStore(tmp_path / "medium")
    s_med = med_store.start_session()
    for index in range(6):
        text = (
            "Persistent tinnitus kept me awake last week"
            if index == 0
            else f"Quiet afternoon walk number {index}"
        )
        med_store.save_turn(s_med, text, "Noted.", [])
    rare_ctx = med_store.retrieve_case_context("tinnitus")
    assert len(rare_ctx.relevant_excerpts) == 1
    assert "tinnitus" in rare_ctx.relevant_excerpts[0].quote.casefold()

    # Sentence-initial "Today" must not trigger a 1-term entity false positive.
    today_store = MemoryStore(tmp_path / "today")
    s_today = today_store.start_session()
    today_store.save_turn(s_today, "Today I cooked pasta", "Nice.", [])
    today_store.save_turn(s_today, "The beach was sunny", "Good.", [])
    today_store.save_turn(s_today, "Reading a novel slowly", "Relaxing.", [])
    assert today_store.retrieve_case_context("Today feels strange").relevant_excerpts == []


def test_latest_session_and_session_id_suppress_forgotten_anchors(tmp_path) -> None:
    class SynonymEmbedder:
        def _vec(self, text: str) -> list[float]:
            folded = text.casefold()
            if any(word in folded for word in ("gravidanza", "incinta")):
                return [1.0, 0.0, 0.0]
            return [0.0, 1.0, 0.0]

        def embed_documents_sync(self, docs: list[str]) -> SimpleNamespace:
            return SimpleNamespace(embeddings=[self._vec(doc) for doc in docs])

        def embed_query_sync(self, query: str) -> SimpleNamespace:
            return SimpleNamespace(embeddings=[self._vec(query)])

    store = _store(tmp_path, SynonymEmbedder())
    t0 = datetime(2026, 4, 1, 10, tzinfo=UTC)
    s1 = store.start_session(t0)
    store.save_turn(s1, "Mia sorella e incinta", "Come ti senti?", [], t0)
    store.close_session(
        s1,
        summary="Ha parlato della sorella incinta.",
        themes=["sorella incinta"],
        now=t0 + timedelta(hours=1),
    )
    # Forget with synonym term "gravidanza" (0 lexical overlap with "incinta", cosine 1.0).
    s2 = store.start_session(t0 + timedelta(days=1))
    req = "Per favore dimentica tutto sulla gravidanza"
    req_id = store.save_turn(s2, req, "Fatto.", [], t0 + timedelta(days=1))
    store.forget_content([], "Per favore dimentica", req_id, req, topic_terms=["gravidanza"])

    ctx = store.retrieve_case_context("ciao come va")
    assert ctx.latest_session is not None
    assert ctx.latest_session.id == s1.id
    assert ctx.latest_session.summary == ""
    assert ctx.latest_session.themes == []

    drill = store.retrieve_case_context("ciao", session_id=s1.id)
    assert drill.relevant_sessions == []
    assert drill.latest_session is not None and drill.latest_session.summary == ""


def test_forget_content_correction_and_correct_claim_keep_correcting_round(tmp_path) -> None:
    store = MemoryStore(tmp_path)
    t0 = datetime(2026, 5, 1, 10, tzinfo=UTC)
    s1 = store.start_session(t0)
    old = "I work at Acme Corp in Milan"
    m1 = store.save_turn(s1, old, "Noted.", [], t0)
    c1 = store.add_user_reports(
        [UserReport(kind=MemoryKind.PATTERN, content=old, evidence_quote=old)], m1, old, now=t0
    )[0]
    store.close_session(s1, summary="Works at Acme Corp in Milan.", now=t0 + timedelta(hours=1))

    s2 = store.start_session(t0 + timedelta(days=2))
    corr = "Actually I do not work at Acme Corp in Milan anymore, I moved to Turin."
    m2 = store.save_turn(s2, corr, "Thanks for updating me.", [], t0 + timedelta(days=2))
    store.forget_content(
        [old],
        "Actually I do not work at Acme Corp in Milan anymore",
        m2,
        corr,
        keep_request_round=True,
    )

    assert c1.id not in {item.id for item in store.list_claims()}
    assert m1 in store._excluded_round_ids()
    assert m2 not in store._excluded_round_ids()
    assert not store.reflection_withheld(s2.id)
    ctx = store.retrieve_case_context("moved to Turin")
    assert any(item.message_id == m2 for item in ctx.relevant_excerpts)

    # Same protection for correct_claim when the correcting message negates the old wording.
    old_habit = "I drink espresso every single midnight"
    s3 = store.start_session(t0 + timedelta(days=5))
    m3 = store.save_turn(s3, old_habit, "Noted.", [], t0 + timedelta(days=5))
    c2 = store.add_user_reports(
        [UserReport(kind=MemoryKind.PATTERN, content=old_habit, evidence_quote=old_habit)],
        m3,
        old_habit,
        now=t0 + timedelta(days=5),
    )[0]
    store.close_session(s3, summary="Midnight espresso.", now=t0 + timedelta(days=5, hours=1))

    s4 = store.start_session(t0 + timedelta(days=6))
    corr2 = "No, I do not drink espresso every single midnight anymore, I drink chamomile"
    m4 = store.save_turn(s4, corr2, "Got it.", [], t0 + timedelta(days=6))
    store.correct_claim(
        ClaimCorrection(
            memory_id=c2.id,
            correction_quote="I do not drink espresso every single midnight anymore",
            replacement_quote="I drink chamomile",
        ),
        m4,
        corr2,
        now=t0 + timedelta(days=6),
    )
    assert m3 in store._excluded_round_ids()
    assert m4 not in store._excluded_round_ids()
    assert not store.reflection_withheld(s4.id)
    ctx2 = store.retrieve_case_context("drink chamomile")
    assert any(item.message_id == m4 for item in ctx2.relevant_excerpts)


def test_forget_content_clears_summary_only_session_reflections_and_counts_them(tmp_path) -> None:
    store = MemoryStore(tmp_path)
    t0 = datetime(2026, 6, 1, 10, tzinfo=UTC)
    s1 = store.start_session(t0)
    # Round does NOT mention "Imogen", only the closed session's summary does.
    store.save_turn(s1, "We had a tense dinner on Sunday", "Tell me more.", [], t0)
    store.close_session(
        s1,
        summary="Talked about Imogen during Sunday dinner.",
        themes=["family tension"],
        open_questions=["How to set boundaries next Sunday?"],
        now=t0 + timedelta(hours=1),
    )

    preview = store.preview_forget_matches(topic_terms=["Imogen"])
    assert preview["matching_sessions"] == 1

    s2 = store.start_session(t0 + timedelta(days=1))
    req = "Please forget anything about Imogen"
    req_id = store.save_turn(s2, req, "Done.", [], t0 + timedelta(days=1))
    result = store.forget_content([], "Please forget", req_id, req, topic_terms=["Imogen"])

    reloaded = next(item for item in store.list_sessions() if item.id == s1.id)
    assert reloaded.summary == ""
    assert reloaded.themes == []
    assert reloaded.open_questions == []
    # Both s1 (summary match) and s2 (request round) are counted; s1 is not silently dropped.
    assert result["matching_sessions"] == 2


def test_forgotten_topics_anchor_precision_cutoff_revisit_and_legacy_tombstone(tmp_path) -> None:
    class MultiTopicEmbedder:
        def _vec(self, text: str) -> list[float]:
            folded = text.casefold()
            has_preg = any(w in folded for w in ("pregnant", "gravidanza", "incinta"))
            has_pottery = any(w in folded for w in ("pottery", "clay", "glaze"))
            has_legacy = "legacyanchor" in folded or "legacysecret" in folded
            v = [
                1.0 if has_preg else 0.0,
                1.0 if has_pottery else 0.0,
                1.0 if has_legacy else 0.0,
                0.0,
            ]
            if v == [0.0, 0.0, 0.0, 0.0]:
                v[3] = 1.0
            return v

        def embed_documents_sync(self, docs: list[str]) -> SimpleNamespace:
            return SimpleNamespace(embeddings=[self._vec(doc) for doc in docs])

        def embed_query_sync(self, query: str) -> SimpleNamespace:
            return SimpleNamespace(embeddings=[self._vec(query)])

    store = _store(tmp_path, MultiTopicEmbedder())
    t0 = datetime(2026, 7, 1, 10, tzinfo=UTC)

    # Multi-topic round: forgetting the pregnancy quote must NOT embed the pottery half as anchor!
    s1 = store.start_session(t0)
    store.save_turn(
        s1,
        "My sister Anna is pregnant and I also started pottery classes on Tuesdays",
        "That is a lot going on.",
        [],
        t0,
    )
    m_pottery = store.save_turn(
        s1,
        "I love my Tuesday pottery classes with clay and glaze",
        "Sounds grounding.",
        [],
        t0 + timedelta(minutes=5),
    )
    store.close_session(
        s1, summary="Spoke about sister being pregnant.", now=t0 + timedelta(hours=1)
    )

    s2 = store.start_session(t0 + timedelta(days=2))
    req = "Please forget what I said about my sister being pregnant"
    req_id = store.save_turn(s2, req, "Done.", [], t0 + timedelta(days=2))
    store.forget_content(
        ["My sister Anna is pregnant"],
        "Please forget",
        req_id,
        req,
        topic_terms=["pregnant"],
    )

    # Unrelated pottery round MUST remain retrievable (m1 full body was not embedded as anchor).
    pottery_ctx = store.retrieve_case_context("pottery clay glaze")
    assert any(item.message_id == m_pottery for item in pottery_ctx.relevant_excerpts)
    assert "pregnant" not in _visible(store, "sister pregnant")

    # Voluntary revisit AFTER the forget cutoff MUST NOT be blackholed!
    s3 = store.start_session(t0 + timedelta(days=10))
    revisit_text = "I feel ready to talk about my sister being pregnant again now"
    m_revisit = store.save_turn(
        s3, revisit_text, "We can talk about it.", [], t0 + timedelta(days=10)
    )
    revisit_claim = store.add_user_reports(
        [
            UserReport(
                kind=MemoryKind.PATTERN,
                content=revisit_text,
                evidence_quote=revisit_text,
            )
        ],
        m_revisit,
        revisit_text,
        now=t0 + timedelta(days=10),
    )[0]
    store.close_session(
        s3,
        summary="User voluntarily revisited sister being pregnant.",
        now=t0 + timedelta(days=10, hours=1),
    )

    revisit_ctx = store.retrieve_case_context("sister pregnant again")
    assert any(item.message_id == m_revisit for item in revisit_ctx.relevant_excerpts)
    assert any(item.id == revisit_claim.id for item in revisit_ctx.user_reports)
    assert revisit_ctx.latest_session is not None
    assert "pregnant" in revisit_ctx.latest_session.summary.casefold()
    # Earlier forgotten session s1 still stays hidden.
    assert all(item.id != s1.id for item in revisit_ctx.relevant_sessions)

    # Backward-compatible deserialization of legacy forgotten_topics JSON (no entries/cutoffs).
    legacy_store = _store(tmp_path / "legacy", MultiTopicEmbedder())
    ls = legacy_store.start_session(t0)
    legacy_store.save_turn(ls, "This mentions legacysecret details", "Noted.", [], t0)
    legacy_store._write_state(
        "forgotten_topics",
        json.dumps({"terms": ["legacysecret"], "anchors": {}}).encode(),
    )
    assert "legacysecret" not in _visible(legacy_store, "legacysecret details")


def test_empty_query_and_all_entity_types_enforce_forgotten_terms_and_anchors(tmp_path) -> None:
    class SynonymEmbedder:
        def _vec(self, text: str) -> list[float]:
            folded = text.casefold()
            if any(word in folded for word in ("gravidanza", "incinta")):
                return [1.0, 0.0, 0.0]
            return [0.0, 1.0, 0.0]

        def embed_documents_sync(self, docs: list[str]) -> SimpleNamespace:
            return SimpleNamespace(embeddings=[self._vec(doc) for doc in docs])

        def embed_query_sync(self, query: str) -> SimpleNamespace:
            return SimpleNamespace(embeddings=[self._vec(query)])

    embedder = SynonymEmbedder()
    store = _store(tmp_path, embedder)
    t0 = datetime(2026, 8, 1, 10, tzinfo=UTC)

    s1 = store.start_session(t0)
    m1 = store.save_turn(s1, "Mia sorella e incinta e non dormo bene", "Capisco.", [], t0)
    claim = store.add_user_reports(
        [
            UserReport(
                kind=MemoryKind.PATTERN,
                content="Mia sorella e incinta e non dormo bene",
                evidence_quote="Mia sorella e incinta e non dormo bene",
            )
        ],
        m1,
        "Mia sorella e incinta e non dormo bene",
        now=t0,
    )[0]
    store.create_intervention(
        skill="take-a-small-step",
        description="Scrivere due righe per mia sorella incinta",
        state=InterventionState.AGREED,
        linked_claim_ids=[claim.id],
        evidence_message_id=m1,
        now=t0,
    )
    # Process preference with paraphrased content whose evidence.quote carries the forgotten topic.
    pref_text = "non fare domande sulla notizia della sorella incinta"
    m_pref = store.save_turn(s1, pref_text, "Ok.", [], t0 + timedelta(minutes=2))
    store.record_process_preference(
        "non fare domande sulla notizia",
        pref_text,
        m_pref,
        pref_text,
        now=t0 + timedelta(minutes=2),
    )
    supp_text = "Vorrei parlarne con un amica fidata per la sorella incinta"
    m_supp = store.save_turn(s1, supp_text, "Ok.", [], t0 + timedelta(minutes=4))
    store.record_support_choice(
        supp_text,
        supp_text,
        m_supp,
        supp_text,
        now=t0 + timedelta(minutes=4),
    )
    store.close_session(
        s1,
        summary="Ha parlato della sorella incinta.",
        themes=["sorella incinta"],
        now=t0 + timedelta(hours=1),
    )

    # Pre-index via a query before forgetting, then forget by synonym "gravidanza".
    store.retrieve_case_context("sorella incinta")

    s2 = store.start_session(t0 + timedelta(days=2))
    req = "Per favore dimentica tutto sulla gravidanza"
    req_id = store.save_turn(s2, req, "Fatto.", [], t0 + timedelta(days=2))
    store.forget_content([], "Per favore dimentica", req_id, req, topic_terms=["gravidanza"])

    # Cold process + whitespace-only query with since/until + follow_up_before!
    cold = _store(tmp_path, embedder)
    empty_ctx = cold.retrieve_case_context(
        "   ",
        since="2026-07-30",
        until="2026-08-10",
        follow_up_before=(t0 + timedelta(days=3)).isoformat(),
        now=t0 + timedelta(days=3),
    )
    assert "incinta" not in empty_ctx.model_dump_json().casefold()
    assert empty_ctx.user_reports == []
    assert empty_ctx.active_interventions == []
    assert empty_ctx.follow_up_due == []
    assert empty_ctx.process_preferences == []
    assert empty_ctx.support_choices == []
    assert empty_ctx.relevant_excerpts == []
    assert empty_ctx.latest_session is not None and empty_ctx.latest_session.summary == ""

    # Normal query also filters interventions, preferences, support choices, claims, and sessions.
    normal_ctx = cold.retrieve_case_context(
        "sorella incinta domande notizia",
        follow_up_before=(t0 + timedelta(days=3)).isoformat(),
        now=t0 + timedelta(days=3),
    )
    assert "incinta" not in normal_ctx.model_dump_json().casefold()
    assert normal_ctx.active_interventions == []
    assert normal_ctx.process_preferences == []
    assert normal_ctx.support_choices == []


def test_session_id_drilldown_keeps_12_excerpts_without_broad(tmp_path) -> None:
    store = MemoryStore(tmp_path)
    t0 = datetime(2026, 9, 1, 9, tzinfo=UTC)
    session = store.start_session(t0)
    for index in range(14):
        store.save_turn(
            session,
            f"Session drilldown note number {index}",
            f"Reply {index}",
            [],
            t0 + timedelta(minutes=index),
        )
    store.close_session(session, summary="Fourteen turns.", now=t0 + timedelta(hours=1))

    ctx = store.retrieve_case_context("drilldown", session_id=session.id, broad=False)
    assert len(ctx.relevant_excerpts) == 12


def test_cache_generation_blocks_stale_writebacks_and_prunes_ram_on_delete(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = _store(tmp_path)
    t0 = datetime(2026, 9, 10, 9, tzinfo=UTC)
    s1 = store.start_session(t0)
    r1 = store.save_turn(s1, "I sleep badly at night every Monday", "Tell me more.", [], t0)
    r2 = store.save_turn(
        s1, "Boat trip on the lake was calm", "Nice.", [], t0 + timedelta(minutes=5)
    )
    store.close_session(s1, summary="Sleep and lake.", now=t0 + timedelta(hours=1))

    # Populate all four in-RAM caches.
    store.retrieve_case_context("sleep badly at night")
    assert r1 in store._round_cache
    assert r1 in store._round_token_index.doc_tfs
    assert str(r1) in store._vector_tables["round"].rows
    assert len(store._query_vector_cache) == 1

    # Forgetting immediately prunes suppressed round from RAM caches and clears query cache.
    s2 = store.start_session(t0 + timedelta(days=1))
    req = "Please forget what I said about sleeping badly"
    req_id = store.save_turn(s2, req, "Done.", [], t0 + timedelta(days=1))
    gen_before = store._cache_generation
    store.forget_content(["I sleep badly at night"], "Please forget", req_id, req)
    assert store._cache_generation > gen_before
    assert r1 not in store._round_cache
    assert r1 not in store._round_token_index.doc_tfs
    assert str(r1) not in store._vector_tables["round"].rows
    assert len(store._query_vector_cache) == 0

    # Deleting a session immediately prunes its remaining rounds from RAM caches.
    store.retrieve_case_context("boat lake")
    assert r2 in store._round_cache
    assert r2 in store._round_token_index.doc_tfs
    assert str(r2) in store._vector_tables["round"].rows
    assert store.delete_session(s1.id) is True
    assert r2 not in store._round_cache
    assert r2 not in store._round_token_index.doc_tfs
    assert str(r2) not in store._vector_tables["round"].rows
    assert len(store._query_vector_cache) == 0

    # Simulate concurrent delete_all() mid-decryption in _sync_round_token_index & _cached_rounds.
    s3 = store.start_session(t0 + timedelta(days=2))
    r3 = store.save_turn(s3, "Concurrent cache race check", "Ok.", [], t0 + timedelta(days=2))
    refs = {ref.id: ref for ref in store._round_refs()}
    store._clear_caches()

    real_decrypt = store._decrypt_rounds

    def racing_decrypt(batch):
        items = list(real_decrypt(batch))
        # Concurrent wipe happens while _cache_lock is released during decryption.
        store.delete_all()
        return iter(items)

    with monkeypatch.context() as patch:
        patch.setattr(store, "_decrypt_rounds", racing_decrypt)
        store._sync_round_token_index(refs)
    assert r3 not in store._round_token_index.doc_tfs

    # Repeat for _cached_rounds.
    s4 = store.start_session(t0 + timedelta(days=3))
    r4 = store.save_turn(s4, "Second concurrent race check", "Ok.", [], t0 + timedelta(days=3))
    refs4 = store._round_refs()
    store._clear_caches()
    with monkeypatch.context() as patch:
        patch.setattr(store, "_decrypt_rounds", racing_decrypt)
        store._cached_rounds(refs4)
    assert r4 not in store._round_cache
