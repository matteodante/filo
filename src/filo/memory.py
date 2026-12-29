"""Encrypted longitudinal case memory backed by standard-library SQLite."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import math
import os
import re
import sqlite3
import tempfile
import threading
import time
import unicodedata
from collections import Counter, OrderedDict
from collections.abc import Callable, Generator, Iterable, Iterator, Sequence
from contextlib import contextmanager, nullcontext, suppress
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from difflib import SequenceMatcher
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Any, Literal
from uuid import uuid4

import numpy as np
from cryptography.exceptions import InvalidTag
from cryptography.fernet import Fernet, InvalidToken
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from pydantic import BaseModel, ConfigDict, Field, model_validator
from pydantic_ai import Embedder, ModelMessage, ModelMessagesTypeAdapter

from filo._fs import restrict_owner_only

SESSION_GAP = timedelta(hours=8)
LOCAL_OLLAMA_EMBEDDINGS_URL = "http://localhost:11434/v1"
# Filo stores start their own schema lineage at filo-1. Every later schema change raises the
# generation and adds the step that brings a store from the previous one to it.
SCHEMA_GENERATION = 2
SCHEMA_VERSION = f"filo-{SCHEMA_GENERATION}".encode()
SCHEMA_MARKER = re.compile(rb"filo-([1-9][0-9]*)")
AEAD_VERSION = b"\x02"
AEAD_NONCE_BYTES = 12
AEAD_TAG_BYTES = 16
HKDF_AEAD_INFO = b"filo:aead:v2"
HKDF_HMAC_INFO = b"filo:hmac:v2"
ShortText = Annotated[str, Field(min_length=1, max_length=500)]
# Ordered forward steps: MIGRATIONS[n] brings a filo-n store to filo-(n + 1). Each step receives
# the store, so it can decrypt and re-encrypt payloads, and the connection holding the exclusive
# migration transaction; it must not commit.
MIGRATIONS: dict[int, Callable[[MemoryStore, sqlite3.Connection], None]] = {}
LEGACY_THERAPIST_DATABASE = "thera.db"
SCHEMA_STATEMENTS = """
CREATE TABLE IF NOT EXISTS state (
    name TEXT PRIMARY KEY, payload BLOB NOT NULL,
    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS sessions (
    id TEXT PRIMARY KEY, started_at TEXT NOT NULL,
    last_activity_at TEXT NOT NULL, ended_at TEXT, payload BLOB NOT NULL
);
CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT NOT NULL,
    role TEXT NOT NULL, created_at TEXT NOT NULL, payload BLOB NOT NULL,
    FOREIGN KEY(session_id) REFERENCES sessions(id) ON DELETE CASCADE
);
CREATE TABLE IF NOT EXISTS memory_items (
    id TEXT PRIMARY KEY, kind TEXT NOT NULL, origin TEXT NOT NULL,
    fit TEXT NOT NULL, lifecycle TEXT NOT NULL,
    first_seen_at TEXT NOT NULL, last_seen_at TEXT NOT NULL,
    payload BLOB NOT NULL
);
CREATE TABLE IF NOT EXISTS interventions (
    id TEXT PRIMARY KEY, state TEXT NOT NULL,
    updated_at TEXT NOT NULL, payload BLOB NOT NULL
);
CREATE TABLE IF NOT EXISTS process_preferences (
    id TEXT PRIMARY KEY, updated_at TEXT NOT NULL, payload BLOB NOT NULL
);
CREATE TABLE IF NOT EXISTS support_choices (
    id TEXT PRIMARY KEY, updated_at TEXT NOT NULL, payload BLOB NOT NULL
);
CREATE TABLE IF NOT EXISTS semantic_index (
    entity_type TEXT NOT NULL, entity_id TEXT NOT NULL,
    model TEXT NOT NULL, content_hash TEXT NOT NULL,
    dimensions INTEGER NOT NULL, payload BLOB NOT NULL,
    PRIMARY KEY(entity_type, entity_id)
);
CREATE TABLE IF NOT EXISTS telegram_outbox (
    id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT NOT NULL, payload BLOB NOT NULL
);
CREATE TABLE IF NOT EXISTS wellbeing_checks (
    id TEXT PRIMARY KEY, created_at TEXT NOT NULL, payload BLOB NOT NULL
);
"""
DEFAULT_STALE_HYPOTHESIS_DAYS = 180
BUSY_TIMEOUT_SECONDS = 10.0
# Calibrated for Qwen3-Embedding-0.6B on 384 synthetic Italian/English query-memory pairs
# (scripts/calibrate_semantic_floor.py): 0.20 let 90% of unrelated pairs through, 0.40 lets 4%
# through while keeping 67% of related pairs. Ranking then keeps only the top items above it.
MIN_SEMANTIC_RELEVANCE = 0.4
# Rounds are the primary memory and score lower than claims for the same meaning, most of all
# across languages. On the W0.6 retrieval benchmark (docs/evidence/offline-instruments-2026-10.md)
# 0.40 kept 60% of relevant round pairs; 0.35 keeps 79% and lets 7% of unrelated ones through, which
# the per-type cut then bounds.
MIN_ROUND_RELEVANCE = 0.35
# A long round shares some four-letter word with almost any query, so one shared token is not
# evidence of relevance for rounds and sessions the way it is for a short claim.
MIN_LEXICAL_OVERLAP = 2
# BM25 + dense Reciprocal Rank Fusion (k=60) + MMR diversity parameters.
RRF_K = 60
BM25_K1 = 1.5
BM25_B = 0.75
BM25_MULTI_TERM_FLOOR = 0.15
BM25_RARE_ENTITY_IDF = 1.35
MMR_LAMBDA = 0.75
DEFAULT_EXCERPT_LIMIT = 8
BROAD_EXCERPT_LIMIT = 12
DEFAULT_SESSION_LIMIT = 5
BROAD_SESSION_LIMIT = 8
MAX_EXCERPTS_PER_SESSION = 2
QUERY_VECTOR_CACHE_SIZE = 32
# Embedding is local but not free: a store that predates round indexing, or one restored from
# export, would otherwise embed its whole archive inside one conversation turn. Newest rounds are
# embedded first; older ones stay lexically retrievable until later retrievals index them.
MAX_ROUND_EMBEDDINGS_PER_RETRIEVAL = 64
MIN_FORGET_QUOTE_WORDS = 3
MAX_FORGET_QUOTES = 5
# Conservative cosine ceiling against forgotten round anchors to catch synonym/sibling leaks.
FORGOTTEN_ANCHOR_CEILING = 0.58
# Share of a forgotten wording's tokens that a round must repeat to count as carrying it, which
# catches an assistant reply echoing the story in slightly different order or inflection.
ROUND_CARRY_COVERAGE = 0.75
CONSOLIDATION_CLAIM_LIMIT = 50
# Decrypted round text is cached only for recently used rounds; scans that touch the whole
# archive (forgetting, quote lookup) decrypt as they go and keep nothing.
ROUND_TEXT_CACHE_SIZE = 1_024
# Rounds whose text is read for lexical scoring in one retrieval: the best semantic matches plus
# the most recent ones. Everything else is ranked by its vector alone.
ROUND_LEXICAL_CANDIDATES = 200


def _now() -> datetime:
    return datetime.now(UTC)


def _iso(value: datetime | None = None) -> str:
    return (value or _now()).isoformat()


def _normalized(value: str) -> str:
    return " ".join(value.split()).strip()


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class MemoryKind(StrEnum):
    """Claim kind.

    The user's own claims are a ``preference`` or a ``pattern``: something worth revisiting across
    conversations. Concrete details of the user's life stay in the archived conversation, where
    round retrieval finds them, so there is no fact or event kind.
    """

    PREFERENCE = "preference"
    PATTERN = "pattern"
    HYPOTHESIS = "hypothesis"


ReportKind = Literal[MemoryKind.PREFERENCE, MemoryKind.PATTERN]
"""Kinds a direct user report may take. Both are summaries, so content may restate its quote."""

MIN_PARAPHRASE_QUOTE_WORDS = 4


class TimePrecision(StrEnum):
    DAY = "day"
    MONTH = "month"
    SEASON = "season"
    YEAR = "year"


_TIME_VALUE_PATTERNS = {
    TimePrecision.DAY: re.compile(r"\d{4}-\d{2}-\d{2}"),
    TimePrecision.MONTH: re.compile(r"\d{4}-(0[1-9]|1[0-2])"),
    TimePrecision.SEASON: re.compile(r"\d{4}-(spring|summer|autumn|winter)"),
    TimePrecision.YEAR: re.compile(r"\d{4}"),
}


class TimeExpression(BaseModel):
    """When a reported situation began, exactly as the user dated it.

    ``quote`` is the user's own time expression from the current message. ``value`` may resolve it
    only to the precision the expression itself carries: "last spring" can become a season, never
    a day, and a vague "lately" is not a time expression at all.
    """

    model_config = ConfigDict(extra="forbid")

    quote: str = Field(min_length=1, max_length=100)
    precision: TimePrecision
    value: str | None = Field(
        default=None,
        description="Optional: YYYY-MM-DD, YYYY-MM, YYYY-<season> or YYYY, matching precision.",
    )

    @model_validator(mode="after")
    def value_matches_quote(self) -> TimeExpression:
        if self.value is None:
            return self
        if not _TIME_VALUE_PATTERNS[self.precision].fullmatch(self.value):
            raise ValueError("The time value must use the format of its precision.")
        if self.precision is TimePrecision.DAY:
            datetime.strptime(self.value, "%Y-%m-%d")
        years = set(re.findall(r"\b\d{4}\b", self.quote))
        if years and self.value[:4] not in years:
            raise ValueError("The time value must keep the year the user wrote.")
        return self


class ClaimOrigin(StrEnum):
    USER_STATEMENT = "user_statement"
    AGENT_HYPOTHESIS = "agent_hypothesis"


class ClaimFit(StrEnum):
    NOT_APPLICABLE = "not_applicable"
    NOT_REVIEWED = "not_reviewed"
    FITS = "fits"
    PARTLY_FITS = "partly_fits"
    DOES_NOT_FIT = "does_not_fit"
    UNSURE = "unsure"


class ClaimLifecycle(StrEnum):
    ACTIVE = "active"
    SUPERSEDED = "superseded"
    ARCHIVED = "archived"


class EvidenceRelation(StrEnum):
    SUPPORTS = "supports"
    CORRECTS = "corrects"
    REVIEWS = "reviews"
    CONTRADICTS = "contradicts"


class EvidenceQuality(StrEnum):
    """How faithfully a stored claim preserves the wording of its evidence quote.

    Both levels require an exact quote from the message that produced them, so provenance is
    identical. They differ only in whether the stored content repeats that quote verbatim.
    """

    EXACT_QUOTE = "exact_quote"
    GROUNDED_PARAPHRASE = "grounded_paraphrase"


class MemoryMode(StrEnum):
    STANDARD = "standard"
    TRANSCRIPT_ONLY = "transcript_only"
    EPHEMERAL = "ephemeral"


class InterventionState(StrEnum):
    OFFERED = "offered"
    AGREED = "agreed"
    TRIED = "tried"
    NOT_TRIED = "not_tried"
    STOPPED = "stopped"


class InterventionDecision(StrEnum):
    CONTINUE = "continue"
    SIMPLIFY = "simplify"
    ADAPT = "adapt"
    STOP = "stop"
    DIFFERENT_SUPPORT = "different_support"
    UNDECIDED = "undecided"


class SessionEndReason(StrEnum):
    EXPLICIT = "explicit"
    INACTIVITY = "inactivity"
    CONTEXT_LIMIT = "context_limit"


def valid_intervention_transition(current: InterventionState, target: InterventionState) -> bool:
    allowed = {
        InterventionState.OFFERED: {
            InterventionState.OFFERED,
            InterventionState.AGREED,
            InterventionState.NOT_TRIED,
            InterventionState.STOPPED,
        },
        InterventionState.AGREED: {
            InterventionState.AGREED,
            InterventionState.TRIED,
            InterventionState.NOT_TRIED,
            InterventionState.STOPPED,
        },
        InterventionState.TRIED: {
            InterventionState.TRIED,
            InterventionState.AGREED,
            InterventionState.STOPPED,
        },
        InterventionState.NOT_TRIED: {
            InterventionState.NOT_TRIED,
            InterventionState.AGREED,
            InterventionState.STOPPED,
        },
    }
    return target in allowed.get(current, set())


class RetentionPolicy(StrictModel):
    raw_message_days: int | None = Field(default=None, ge=1)
    session_summary_days: int | None = Field(default=None, ge=1)
    stale_hypothesis_days: int | None = Field(default=None, ge=1)


class WellbeingCheck(StrictModel):
    """One WHO-5 self-report: five answers from 0 (at no time) to 5 (all of the time)."""

    id: str
    created_at: str
    answers: list[Annotated[int, Field(ge=0, le=5)]] = Field(min_length=5, max_length=5)

    @property
    def raw_score(self) -> int:
        return sum(self.answers)

    @property
    def percentage(self) -> int:
        return self.raw_score * 4


class TelegramDelivery(StrictModel):
    chat_id: int
    text: str = Field(min_length=1)
    rich: bool = False


class AppState(StrictModel):
    consent_version: str | None = None
    telegram_consent_version: str | None = None
    telegram_update_offset: int | None = Field(default=None, ge=0)
    default_model: str | None = None
    default_context_window_tokens: int | None = Field(default=None, ge=16_000, le=128_000)
    default_locale: str | None = None
    default_memory_mode: MemoryMode = MemoryMode.STANDARD
    retention_policy: RetentionPolicy = Field(default_factory=RetentionPolicy)
    embedding_model: str | None = None
    telegram_allowed_user_id: int | None = Field(default=None, gt=0)
    pending_hypothesis_id: str | None = None
    pending_intervention_id: str | None = None
    # The optional WHO-5 check: offered unprompted once, then every two weeks only if enabled.
    wellbeing_enabled: bool = False
    wellbeing_invited: bool = False
    wellbeing_offered_at: str | None = None


class EvidenceRef(StrictModel):
    message_id: int
    quote: str | None = Field(default=None, max_length=500)
    relation: EvidenceRelation
    quality: EvidenceQuality
    recorded_at: str


class UserReport(StrictModel):
    kind: ReportKind = Field(
        description="pattern for something that recurs for the user; preference for what they "
        "want or how they want things to go."
    )
    content: str = Field(
        min_length=1,
        max_length=500,
        description="Either the evidence_quote text or a shortening of it that only drops words, "
        "keeping the remaining words in order and keeping every negation.",
    )
    evidence_quote: str = Field(
        min_length=1,
        max_length=500,
        description="A span copied character for character from the current user message, at "
        "least the whole clause that carries the report: include any negation or qualifier that "
        "governs it (what the user was denying or ruling out). If the message corrects earlier "
        "wording, quote only the replacement clause, never the superseded words.",
    )
    aliases: list[str] = Field(
        default_factory=list,
        max_length=5,
        description="Optional retrieval keys, each an exact span of the current user message.",
    )
    merge_into_id: str | None = Field(
        default=None,
        description="ID of an available user report of the same kind that this repeats.",
    )
    valid_from: TimeExpression | None = Field(
        default=None,
        description="Only when the current message dates the situation; never inferred.",
    )
    about_others: bool = Field(
        default=False,
        description="True when the report says what another person did, intends, thinks, or is, "
        "or that the user is being watched, followed, or targeted. It is then kept as the user's "
        "account, never as established fact about that person.",
    )


class ClaimCorrection(StrictModel):
    memory_id: str
    correction_quote: str = Field(min_length=1, max_length=500)
    replacement_quote: str | None = Field(default=None, min_length=1, max_length=500)


class HypothesisReview(StrictModel):
    memory_id: str
    fit: ClaimFit
    evidence_quote: str = Field(min_length=1, max_length=500)
    accepted_wording_quote: str | None = Field(default=None, min_length=1, max_length=500)


class MemoryItem(StrictModel):
    id: str
    kind: MemoryKind
    content: str
    origin: ClaimOrigin
    fit: ClaimFit
    lifecycle: ClaimLifecycle
    evidence: list[EvidenceRef] = Field(default_factory=list)
    aliases: list[str] = Field(default_factory=list, max_length=5)
    superseded_content: list[str] = Field(default_factory=list)
    conflict_ids: list[str] = Field(default_factory=list)
    linked_claim_ids: list[str] = Field(default_factory=list, max_length=10)
    first_seen_at: str
    last_seen_at: str
    last_reviewed_at: str | None = None
    observed_at: str | None = None
    valid_from: TimeExpression | None = None
    # When a correction replaced this claim's wording or superseded it outright; with observed_at
    # it says what the store held as true at a given time.
    superseded_at: str | None = None
    # The user's account of another person or of being targeted, never fact about that person.
    about_others: bool = False


class SessionRecord(StrictModel):
    id: str
    started_at: str
    last_activity_at: str
    ended_at: str | None = None
    summary: str = ""
    themes: list[str] = Field(default_factory=list)
    user_defined_concerns: list[str] = Field(default_factory=list)
    meaningful_changes: list[str] = Field(default_factory=list)
    interventions_discussed: list[str] = Field(default_factory=list)
    tried: list[str] = Field(default_factory=list)
    outcomes: list[str] = Field(default_factory=list)
    unwanted_effects: list[str] = Field(default_factory=list)
    process_feedback: list[str] = Field(default_factory=list)
    support_choices: list[str] = Field(default_factory=list)
    open_questions: list[str] = Field(default_factory=list)
    risk_notes: list[str] = Field(default_factory=list)
    consolidation_error: str | None = None
    end_reason: SessionEndReason | None = None
    context_warning_sent: bool = False
    last_context_tokens: int = Field(default=0, ge=0)
    # Set when content in this still-open session was forgotten; it then closes without a
    # reflection, exactly as a closed session holding forgotten content loses its own.
    reflection_withheld: bool = False


SESSION_REFLECTION_LIST_FIELDS = (
    "themes",
    "user_defined_concerns",
    "meaningful_changes",
    "interventions_discussed",
    "tried",
    "outcomes",
    "unwanted_effects",
    "process_feedback",
    "support_choices",
    "open_questions",
    "risk_notes",
)
"""Every model-written session field besides the summary.

Correction, forgetting, retention and closing all walk this one tuple, so a new reflection field
cannot be left out of a cleanup path.
"""


class InterventionRecord(StrictModel):
    id: str
    skill: str
    description: str = Field(min_length=1, max_length=500)
    linked_claim_ids: list[str] = Field(default_factory=list, max_length=5)
    state: InterventionState
    offered_at: str
    consent_evidence: EvidenceRef | None = None
    evidence_message_ids: list[int] = Field(default_factory=list)
    prediction: str | None = Field(default=None, max_length=500)
    planned_for: str | None = Field(default=None, max_length=500)
    if_then_plan: ShortText | None = None
    context: str | None = Field(default=None, max_length=500)
    outcome: str | None = Field(default=None, max_length=500)
    user_appraisal: str | None = Field(default=None, max_length=500)
    unwanted_effects: str | None = Field(default=None, max_length=500)
    decision: InterventionDecision = InterventionDecision.UNDECIDED
    follow_up_information: str | None = Field(default=None, max_length=500)
    updated_at: str


class ProcessPreference(StrictModel):
    id: str
    content: str
    evidence: EvidenceRef
    created_at: str
    updated_at: str


class SupportChoice(StrictModel):
    id: str
    content: str
    evidence: EvidenceRef
    barrier: str | None = Field(default=None, max_length=500)
    preference: str | None = Field(default=None, max_length=500)
    created_at: str
    updated_at: str


FORMULATION_LIST_FIELDS = (
    "presenting_concerns",
    "situations_and_triggers",
    "emotions_and_body",
    "meanings_and_thoughts",
    "actions_and_coping",
    "short_term_consequences",
    "longer_term_consequences",
    "relationship_patterns",
    "maintaining_factors",
    "strengths_and_protective_factors",
    "exceptions",
    "course_and_duration",
    "functioning_impact",
    "user_explanation",
    "social_and_cultural_context",
    "prior_helpful_or_harmful_support",
    "preferred_help",
    "process_preferences",
    "open_hypotheses",
    "shared_hypotheses",
    "open_questions",
)


class CaseFormulation(StrictModel):
    presenting_concerns: list[str] = Field(default_factory=list)
    situations_and_triggers: list[str] = Field(default_factory=list)
    emotions_and_body: list[str] = Field(default_factory=list)
    meanings_and_thoughts: list[str] = Field(default_factory=list)
    actions_and_coping: list[str] = Field(default_factory=list)
    short_term_consequences: list[str] = Field(default_factory=list)
    longer_term_consequences: list[str] = Field(default_factory=list)
    relationship_patterns: list[str] = Field(default_factory=list)
    maintaining_factors: list[str] = Field(default_factory=list)
    strengths_and_protective_factors: list[str] = Field(default_factory=list)
    exceptions: list[str] = Field(default_factory=list)
    course_and_duration: list[str] = Field(default_factory=list)
    functioning_impact: list[str] = Field(default_factory=list)
    user_explanation: list[str] = Field(default_factory=list)
    social_and_cultural_context: list[str] = Field(default_factory=list)
    prior_helpful_or_harmful_support: list[str] = Field(default_factory=list)
    preferred_help: list[str] = Field(default_factory=list)
    process_preferences: list[str] = Field(default_factory=list)
    open_hypotheses: list[str] = Field(default_factory=list)
    shared_hypotheses: list[str] = Field(default_factory=list)
    open_questions: list[str] = Field(default_factory=list)
    accepted_focus: str | None = None
    proposed_focus: str | None = None
    evidence: dict[str, list[str]] = Field(default_factory=dict)
    last_reviewed_at: str | None = None


class ContextClaim(StrictModel):
    id: str
    kind: MemoryKind
    content: str
    origin: ClaimOrigin
    fit: ClaimFit
    lifecycle: ClaimLifecycle
    evidence: list[EvidenceRef]
    first_seen_at: str
    last_seen_at: str
    last_reviewed_at: str | None
    observed_at: str | None = None
    valid_from: TimeExpression | None = None
    about_others: bool = False
    # The formulation fields this claim supports: the formulation reaches the model only through
    # claims relevant to the turn.
    formulation_fields: list[str] = Field(default_factory=list)
    conflict_ids: list[str]
    semantic_relevance: float | None = None
    lexical_relevance: float = 0.0
    recency_rank: int = 0
    stale: bool = False


class ClaimConflict(StrictModel):
    claim_ids: list[str] = Field(min_length=2, max_length=2)
    claims: list[ContextClaim] = Field(min_length=2, max_length=2)


class ContextSession(StrictModel):
    id: str
    started_at: str
    ended_at: str | None
    summary: str
    themes: list[str]
    meaningful_changes: list[str] = Field(default_factory=list)
    outcomes: list[str]
    unwanted_effects: list[str]
    process_feedback: list[str]
    support_choices: list[str]
    risk_notes: list[str] = Field(default_factory=list)
    semantic_relevance: float | None = None


class ContextIntervention(StrictModel):
    id: str
    skill: str
    description: str
    state: InterventionState
    prediction: str | None
    planned_for: str | None = None
    if_then_plan: ShortText | None = None
    outcome: str | None
    user_appraisal: str | None
    unwanted_effects: str | None
    decision: InterventionDecision
    follow_up_information: str | None
    offered_at: str
    updated_at: str
    semantic_relevance: float | None = None


class ContextPreference(StrictModel):
    id: str
    content: str
    evidence: EvidenceRef
    updated_at: str
    semantic_relevance: float | None = None


class ContextSupportChoice(StrictModel):
    id: str
    content: str
    evidence: EvidenceRef
    barrier: str | None
    preference: str | None
    updated_at: str


class ContextExcerpt(StrictModel):
    """One conversation round: a user message and the reply it received."""

    message_id: int
    quote: str
    assistant_reply: str = ""
    created_at: str
    semantic_relevance: float | None = None
    lexical_relevance: float = 0.0


class CaseContextEnvelope(StrictModel):
    schema_version: int = 3
    today: str | None = None
    latest_session: ContextSession | None = None
    elapsed_since_latest_session: str | None = None
    accepted_focus: str | None = None
    proposed_focus: str | None = None
    user_reports: list[ContextClaim] = Field(default_factory=list)
    hypotheses: list[ContextClaim] = Field(default_factory=list)
    # Hypotheses the user said do not fit, so they are not proposed again.
    rejected_hypotheses: list[ContextClaim] = Field(default_factory=list)
    conflicts: list[ClaimConflict] = Field(default_factory=list)
    relevant_sessions: list[ContextSession] = Field(default_factory=list)
    active_interventions: list[ContextIntervention] = Field(default_factory=list)
    # Agreed experiments from before this session with no reported outcome, on its first turn.
    follow_up_due: list[str] = Field(default_factory=list)
    process_preferences: list[ContextPreference] = Field(default_factory=list)
    support_choices: list[ContextSupportChoice] = Field(default_factory=list)
    relevant_excerpts: list[ContextExcerpt] = Field(default_factory=list)


class CaseContextResult(CaseContextEnvelope):
    pass


class _ForgottenTopicEntry(StrictModel):
    """One forgotten-topic tombstone bounded to records created at or before its request."""

    terms: list[str] = Field(default_factory=list)
    anchors: dict[str, list[str]] = Field(default_factory=dict)
    before_message_id: int | None = None
    before_at: str | None = None


class _ForgottenTopicsState(StrictModel):
    """Encrypted tombstone record for forgotten topics and semantic anchors."""

    terms: list[str] = Field(default_factory=list)
    anchors: dict[str, list[str]] = Field(default_factory=dict)
    entries: list[_ForgottenTopicEntry] = Field(default_factory=list)


@dataclass(frozen=True)
class _ForgottenRule:
    """Decoded forgotten-topic rule with optional message-ID and timestamp cutoff."""

    terms: tuple[str, ...]
    anchors: np.ndarray | None
    before_message_id: int | None
    before_at: str | None

    def applies_to(
        self,
        *,
        message_id: int | None = None,
        timestamp: str | None = None,
    ) -> bool:
        if self.before_message_id is None and self.before_at is None:
            return True
        if self.before_message_id is not None and message_id is not None:
            return message_id <= self.before_message_id
        if self.before_at is not None and timestamp is not None:
            return timestamp <= self.before_at
        return True


@dataclass(frozen=True)
class _ForgottenFilter:
    """Evaluates all recorded forgotten-topic tombstones respecting per-entry cutoffs."""

    rules: tuple[_ForgottenRule, ...] = ()

    @property
    def active(self) -> bool:
        return bool(self.rules)

    @property
    def has_anchors(self) -> bool:
        return any(rule.anchors is not None for rule in self.rules)

    def matches_terms(
        self,
        text: str,
        *,
        message_id: int | None = None,
        timestamp: str | None = None,
    ) -> bool:
        if not text:
            return False
        return any(
            rule.terms
            and rule.applies_to(message_id=message_id, timestamp=timestamp)
            and _matches_any_term(rule.terms, text)
            for rule in self.rules
        )

    def applicable_anchors(
        self,
        *,
        message_id: int | None = None,
        timestamp: str | None = None,
    ) -> np.ndarray | None:
        matrices = [
            rule.anchors
            for rule in self.rules
            if rule.anchors is not None
            and rule.applies_to(message_id=message_id, timestamp=timestamp)
        ]
        if not matrices:
            return None
        if len(matrices) == 1:
            return matrices[0]
        dim = matrices[0].shape[1]
        aligned = [mat for mat in matrices if mat.shape[1] == dim]
        return np.vstack(aligned) if aligned else None


class MemoryError(RuntimeError):
    pass


@dataclass(frozen=True)
class _RoundRef:
    """Plaintext metadata of a round, read without decrypting anything."""

    id: int
    session_id: str
    created_at: str
    reply_id: int | None


class _VectorTable:
    """Unit vectors of one entity type, kept as one float32 matrix and updated in place.

    Rows are added and removed as entities change; scoring is one matrix-vector product over
    the occupied rows. Memory is one row per indexed entity and nothing else.
    """

    def __init__(self) -> None:
        self.ids: list[str] = []
        self.rows: dict[str, int] = {}
        self.hashes: dict[str, str] = {}
        self.matrix = np.zeros((0, 0), dtype=np.float32)

    def reserve(self, rows: int, dimensions: int) -> None:
        """Grow once to hold ``rows`` vectors, instead of doubling while loading them."""
        if self.matrix.shape[1] != dimensions:
            # Empty, or about to be reset by put() for a new dimension.
            self.__init__()
            self.matrix = np.zeros((max(rows, 16), dimensions), dtype=np.float32)
        elif rows > self.matrix.shape[0]:
            grown = np.zeros((rows, dimensions), dtype=np.float32)
            grown[: len(self.ids)] = self.matrix[: len(self.ids)]
            self.matrix = grown

    def put(self, entity_id: str, content_hash: str, unit: np.ndarray) -> None:
        if self.matrix.shape[1] != unit.size:
            # A different model or dimension invalidates every row at once.
            self.__init__()
            self.matrix = np.zeros((16, unit.size), dtype=np.float32)
        row = self.rows.get(entity_id)
        if row is None:
            row = len(self.ids)
            if row == self.matrix.shape[0]:
                grown = np.zeros((max(16, row * 2), unit.size), dtype=np.float32)
                grown[:row] = self.matrix[:row]
                self.matrix = grown
            self.ids.append(entity_id)
            self.rows[entity_id] = row
        self.matrix[row] = unit
        self.hashes[entity_id] = content_hash

    def remove(self, entity_id: str) -> None:
        row = self.rows.pop(entity_id, None)
        self.hashes.pop(entity_id, None)
        if row is None:
            return
        last = len(self.ids) - 1
        if row != last:
            moved = self.ids[last]
            self.ids[row] = moved
            self.rows[moved] = row
            self.matrix[row] = self.matrix[last]
        self.ids.pop()

    def scores(self, query_vector: np.ndarray) -> dict[str, float]:
        if not self.ids or self.matrix.shape[1] != query_vector.size:
            return {}
        values = self.matrix[: len(self.ids)] @ query_vector
        return dict(zip(self.ids, values.tolist(), strict=True))

    def vector(self, entity_id: str) -> np.ndarray | None:
        row = self.rows.get(entity_id)
        if row is None:
            return None
        return self.matrix[row]

    def max_similarity(self, anchors: np.ndarray) -> dict[str, float]:
        if not self.ids or anchors.size == 0 or self.matrix.shape[1] != anchors.shape[1]:
            return {}
        similarities = self.matrix[: len(self.ids)] @ anchors.T
        maxima = similarities.max(axis=1)
        return dict(zip(self.ids, maxima.tolist(), strict=True))


class _TokenIndex:
    """In-RAM inverted token index for BM25 over active rounds (never persisted to SQLite)."""

    def __init__(self) -> None:
        self.doc_tfs: dict[int, dict[str, int]] = {}
        self.doc_lengths: dict[int, int] = {}
        self.doc_timestamps: dict[int, str] = {}
        self.postings: dict[str, set[int]] = {}
        self.total_length = 0

    def put(self, round_id: int, created_at: str, tokens: list[str]) -> None:
        if round_id in self.doc_tfs:
            self.remove(round_id)
        counts = dict(Counter(tokens))
        length = len(tokens)
        self.doc_tfs[round_id] = counts
        self.doc_lengths[round_id] = length
        self.doc_timestamps[round_id] = created_at
        self.total_length += length
        for token in counts:
            self.postings.setdefault(token, set()).add(round_id)

    def remove(self, round_id: int) -> None:
        counts = self.doc_tfs.pop(round_id, None)
        if counts is None:
            return
        self.total_length -= self.doc_lengths.pop(round_id, 0)
        self.doc_timestamps.pop(round_id, None)
        for token in counts:
            posting = self.postings.get(token)
            if posting is not None:
                posting.discard(round_id)
                if not posting:
                    del self.postings[token]

    def clear(self) -> None:
        self.doc_tfs.clear()
        self.doc_lengths.clear()
        self.doc_timestamps.clear()
        self.postings.clear()
        self.total_length = 0

    def score(
        self, query_tokens: set[str], *, allowed_ids: set[int] | None = None
    ) -> tuple[dict[int, float], dict[int, set[str]], dict[str, int], int]:
        total_docs = len(self.doc_tfs) if allowed_ids is None else len(allowed_ids)
        if not total_docs or not query_tokens:
            return {}, {}, {}, total_docs
        if allowed_ids is None:
            avgdl = (self.total_length / len(self.doc_tfs)) if self.doc_tfs else 1.0
        else:
            allowed_len = sum(self.doc_lengths.get(doc_id, 0) for doc_id in allowed_ids)
            avgdl = (allowed_len / total_docs) if allowed_len else 1.0
        if avgdl <= 0.0:
            avgdl = 1.0
        scores: dict[int, float] = {}
        matched: dict[int, set[str]] = {}
        dfs: dict[str, int] = {}
        for token in query_tokens:
            posting = self.postings.get(token)
            if not posting:
                continue
            doc_ids = posting if allowed_ids is None else (posting & allowed_ids)
            df = len(doc_ids)
            if not df:
                continue
            dfs[token] = df
            idf = math.log((total_docs - df + 0.5) / (df + 0.5) + 1.0)
            for doc_id in doc_ids:
                tf = self.doc_tfs[doc_id][token]
                dl = self.doc_lengths[doc_id]
                denom = tf + BM25_K1 * (1.0 - BM25_B + BM25_B * (dl / avgdl))
                scores[doc_id] = scores.get(doc_id, 0.0) + idf * (tf * (BM25_K1 + 1.0)) / denom
                matched.setdefault(doc_id, set()).add(token)
        return scores, matched, dfs, total_docs


@dataclass(frozen=True)
class _Round:
    """A user message and the assistant reply saved with it, keyed by the user message ID."""

    id: int
    session_id: str
    created_at: str
    user: str
    assistant: str
    tokens: frozenset[str]

    @property
    def text(self) -> str:
        return f"{self.user}\n{self.assistant}"


class MemoryStore:
    def __init__(
        self,
        directory: Path | None = None,
        *,
        embedding_model: str | None = None,
        embedder: Embedder | None = None,
        ephemeral: bool = False,
    ) -> None:
        if (
            embedding_model
            and embedder is None
            and not embedding_model.startswith(("sentence-transformers:", "ollama:"))
        ):
            raise ValueError("Semantic memory requires a local embedding model.")
        if embedding_model and embedding_model.startswith("ollama:"):
            os.environ["OLLAMA_BASE_URL"] = LOCAL_OLLAMA_EMBEDDINGS_URL
        self._ephemeral = ephemeral
        self._ephemeral_database: sqlite3.Connection | None = None
        # PydanticAI runs synchronous tools in worker threads; the one in-memory connection is
        # shared across them, so every use of it is serialized.
        self._ephemeral_lock = threading.RLock()
        # Each thread has its own open transaction: a thread must never run its statements inside
        # another thread's transaction, where they would commit or roll back with it.
        self._local = threading.local()
        self._embedding_model = embedding_model or ("injected" if embedder else None)
        self._embedder = embedder or (Embedder(embedding_model) if embedding_model else None)
        # Derived, in-process only: unit vectors keyed by entity and content hash, an inverted
        # token index over active rounds for BM25, a bounded query-vector LRU, and the decrypted
        # text of recently used rounds, which never change once written. Everything is rebuilt
        # from encrypted SQLite on demand and pruned when its source rows disappear.
        self._cache_lock = threading.Lock()
        self._cache_generation = 0
        self._vector_tables: dict[str, _VectorTable] = {}
        self._round_cache: OrderedDict[int, _Round] = OrderedDict()
        self._round_token_index = _TokenIndex()
        self._query_vector_cache: OrderedDict[tuple[str, str], np.ndarray | None] = OrderedDict()
        if ephemeral:
            self.directory = Path(":memory:")
            self.database_path = Path(":memory:")
            encryption_key = Fernet.generate_key()
            self._ephemeral_database = sqlite3.connect(
                ":memory:", autocommit=False, check_same_thread=False
            )
            self._ephemeral_database.execute("PRAGMA foreign_keys = ON")
            self._ephemeral_database.execute("PRAGMA secure_delete = ON")
        else:
            self.directory = directory or Path.home() / ".filo"
            if (self.directory / LEGACY_THERAPIST_DATABASE).exists():
                # Checked before mkdir, chmod, or key access so a Therapist store stays untouched.
                raise MemoryError(
                    "This directory holds a Therapist store, which Filo never reads or modifies. "
                    "Use a new data directory."
                )
            self.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
            restrict_owner_only(self.directory, is_dir=True)
            self.database_path = self.directory / "filo.db"
            encryption_key = self._load_or_create_key()
        raw_key = base64.urlsafe_b64decode(encryption_key)
        self._aead_key = HKDF(
            algorithm=hashes.SHA256(), length=32, salt=None, info=HKDF_AEAD_INFO
        ).derive(raw_key)
        self._hash_key = HKDF(
            algorithm=hashes.SHA256(), length=32, salt=None, info=HKDF_HMAC_INFO
        ).derive(raw_key)
        self._aead = AESGCM(self._aead_key)
        self._legacy_fernet = Fernet(encryption_key)
        self._legacy_hash_key = encryption_key
        self._initialize_schema()

    def close(self) -> None:
        """Clear in-process caches and close the ephemeral database if open."""
        self._clear_caches()
        if self._ephemeral_database is not None:
            with self._ephemeral_lock:
                self._ephemeral_database.close()
                self._ephemeral_database = None

    def _initialize_schema(self) -> None:
        if self._ephemeral:
            with self.transaction():
                self._apply_schema(fresh=True)
            return
        # The whole check, any migration and the schema statements run in one transaction that
        # holds the write lock from the start, so no other process can migrate, write, or settle
        # a recovery copy between reading the marker and acting on it.
        database = sqlite3.connect(
            self.database_path, autocommit=True, timeout=BUSY_TIMEOUT_SECONDS
        )
        try:
            database.execute("PRAGMA foreign_keys = ON")
            database.execute("PRAGMA secure_delete = ON")
            try:
                database.execute("BEGIN IMMEDIATE")
            except sqlite3.OperationalError as error:
                raise MemoryError(
                    "Another Filo process is updating the data store. Try again shortly."
                ) from error
            self._transaction = database
            try:
                self._open_locked(database)
                database.execute("COMMIT")
            except BaseException:
                if database.in_transaction:
                    database.execute("ROLLBACK")
                self._clear_caches()
                raise
            finally:
                self._transaction = None
        finally:
            database.close()
        if self.database_path.exists():
            restrict_owner_only(self.database_path)

    def _open_locked(self, database: sqlite3.Connection) -> None:
        tables = {
            row[0]
            for row in database.execute("SELECT name FROM sqlite_master WHERE type = 'table'")
        }
        if not tables:
            self._apply_schema(fresh=True)
            return
        generation = _schema_generation(
            self._read_schema_marker(database) if "state" in tables else None
        )
        if generation is None or generation > SCHEMA_GENERATION:
            # Anything without a known marker, including a store written by a newer Filo, is
            # rejected before a table is created, so it is left unmodified.
            raise MemoryError(
                "This data store uses an unknown or newer schema. Use the Filo version that "
                "wrote it, or a new data directory."
            )
        if _predates_w2_5(database, tables):
            raise MemoryError(
                "This data store is a Filo development store from before W2.5, whose layout the "
                "unreleased filo-1 schema has since dropped. Use a fresh data directory."
            )
        if generation < SCHEMA_GENERATION:
            self._migrate(database, generation)
        self._apply_schema(fresh=False)

    def _read_schema_marker(self, database: sqlite3.Connection) -> bytes | None:
        """Read ``state.schema_version``, accepting filo-1 Fernet only during initial detection."""
        row = database.execute("SELECT payload FROM state WHERE name = 'schema_version'").fetchone()
        if row is None:
            return None
        payload: bytes = row[0]
        if payload[:1] == AEAD_VERSION:
            return self._decrypt(payload, aad=_aad("state", "schema_version"))
        return self._decrypt_v1(payload)

    def _apply_schema(self, *, fresh: bool) -> None:
        # Individual statements, unlike executescript, stay inside one transaction, so the
        # tables and the schema marker commit together or not at all.
        with self._connect() as database:
            for statement in SCHEMA_STATEMENTS.split(";"):
                if statement.strip():
                    database.execute(statement)
            if fresh:
                self._write_state("schema_version", SCHEMA_VERSION)
            # A plain integer every transaction can check without decrypting, so a process
            # started before an upgrade stops instead of writing the old layout into it.
            database.execute(f"PRAGMA user_version = {SCHEMA_GENERATION}")

    def _migrate(self, database: sqlite3.Connection, generation: int) -> None:
        """Bring an older store forward inside the caller's write transaction.

        The steps run, and the result must pass integrity and foreign-key checks and decrypt its
        new marker before the caller commits. Any failure rolls the whole transaction back, and
        SQLite's rollback journal does the same for a process that dies before the commit
        completes, so the store is either fully migrated or unchanged. No copy is taken: it would
        never be used on any of those paths and would double the disk an upgrade needs.
        """
        try:
            database.execute("PRAGMA defer_foreign_keys = ON")
            for step in range(generation, SCHEMA_GENERATION):
                MIGRATIONS[step](self, database)
            self._write_state("schema_version", SCHEMA_VERSION)
            (integrity,) = database.execute("PRAGMA integrity_check").fetchone()
            if integrity != "ok" or database.execute("PRAGMA foreign_key_check").fetchall():
                raise MemoryError("The migrated store failed verification.")
            if self._read_state("schema_version") != SCHEMA_VERSION:
                raise MemoryError("The migrated store failed verification.")
        except Exception as error:
            raise MemoryError("Updating the data store failed; it was left unchanged.") from error

    def load_app_state(self) -> AppState:
        payload = self._read_state("app")
        return AppState() if payload is None else AppState.model_validate_json(payload)

    def save_app_state(self, state: AppState) -> None:
        self._write_state("app", state.model_dump_json().encode())

    def record_failure(self, kind: str, error_class: str, now: datetime | None = None) -> None:
        """Keep the last failed turn's kind and exception class, never its content."""
        payload = {"kind": kind, "error_class": error_class, "at": _iso(now or _now())}
        self._write_state("last_failure", json.dumps(payload).encode())

    def last_failure(self) -> dict[str, str] | None:
        payload = self._read_state("last_failure")
        return None if payload is None else json.loads(payload)

    def load_formulation(self) -> CaseFormulation:
        payload = self._read_state("formulation")
        return (
            CaseFormulation() if payload is None else CaseFormulation.model_validate_json(payload)
        )

    def save_formulation(self, formulation: CaseFormulation, now: datetime | None = None) -> None:
        existing_focus = self.load_formulation().accepted_focus
        if formulation.accepted_focus != existing_focus:
            raise ValueError("Use set_focus with exact current-user evidence to accept a focus.")
        self._save_formulation(formulation, now)

    def _save_formulation(self, formulation: CaseFormulation, now: datetime | None = None) -> None:
        formulation.last_reviewed_at = _iso(now)
        self._write_state("formulation", formulation.model_dump_json().encode())

    def set_focus(
        self,
        focus: str,
        *,
        accepted: bool,
        evidence_quote: str | None = None,
        evidence_text: str | None = None,
        now: datetime | None = None,
    ) -> CaseFormulation:
        """Persist a proposed focus or an exact user-accepted focus.

        The conversation tool validates accepted wording early so the model can retry. This store
        check is the final backstop for callers added outside that tool path.
        """
        focus = _normalized(focus)
        if not focus:
            raise ValueError("Focus cannot be empty.")
        if accepted:
            if evidence_text is None:
                raise ValueError("An accepted focus requires the current user message.")
            if not _supported_quote(focus, evidence_text) or not _supported_quote(
                evidence_quote, evidence_text
            ):
                raise ValueError(
                    "An accepted focus and its evidence must be exact current-user text."
                )
            if not all(
                quote_keeps_clause_polarity(quoted, evidence_text)
                for quoted in (focus, evidence_quote)
                if quoted
            ):
                raise ValueError("An accepted focus may not quote across its negation.")
        formulation = self.load_formulation()
        if accepted:
            formulation.accepted_focus = focus
            formulation.proposed_focus = None
        else:
            formulation.proposed_focus = focus
        self._save_formulation(formulation, now)
        return formulation

    def save_formulation_links(
        self,
        links: dict[str, list[str]],
        *,
        proposed_focus: str | None = None,
        merge_existing: bool = False,
        remove_links: dict[str, list[str]] | None = None,
        now: datetime | None = None,
    ) -> CaseFormulation:
        active = {item.id: item for item in self.list_claims()}
        existing = self.load_formulation()
        if merge_existing:
            remove_links = remove_links or {}
            links = {
                field_name: list(
                    dict.fromkeys(
                        [
                            *(
                                item_id
                                for item_id in existing.evidence.get(field_name, [])
                                if item_id not in remove_links.get(field_name, [])
                            ),
                            *links.get(field_name, []),
                        ]
                    )
                )[:5]
                for field_name in FORMULATION_LIST_FIELDS
            }
        formulation = CaseFormulation(
            accepted_focus=existing.accepted_focus,
            proposed_focus=proposed_focus,
        )
        for field_name in FORMULATION_LIST_FIELDS:
            ids = []
            for item_id in links.get(field_name, [])[:5]:
                item = active.get(item_id)
                if item is None or not _claim_allowed_in_formulation(item, field_name):
                    continue
                ids.append(item_id)
            if ids:
                setattr(
                    formulation, field_name, [_formulation_text(active[item_id]) for item_id in ids]
                )
                formulation.evidence[field_name] = ids
        self.save_formulation(formulation, now)
        return formulation

    def start_session(self, now: datetime | None = None) -> SessionRecord:
        timestamp = _iso(now)
        session = SessionRecord(
            id=uuid4().hex[:12], started_at=timestamp, last_activity_at=timestamp
        )
        with self._connect() as database:
            database.execute(
                "INSERT INTO sessions(id, started_at, last_activity_at, payload) "
                "VALUES (?, ?, ?, ?)",
                (
                    session.id,
                    timestamp,
                    timestamp,
                    self._encrypt_model(session, aad=_aad("sessions", session.id)),
                ),
            )
        return session

    def active_session(self) -> SessionRecord | None:
        with self._connect() as database:
            row = database.execute(
                "SELECT id, payload FROM sessions WHERE ended_at IS NULL "
                "ORDER BY started_at DESC LIMIT 1"
            ).fetchone()
        return (
            None
            if row is None
            else self._decrypt_model(row[1], SessionRecord, aad=_aad("sessions", row[0]))
        )

    def session_expired(self, session: SessionRecord, now: datetime | None = None) -> bool:
        return (now or _now()) - datetime.fromisoformat(session.last_activity_at) >= SESSION_GAP

    def save_session(self, session: SessionRecord) -> None:
        with self.transaction(), self._connect() as database:
            self._keep_stored(database, session)
            database.execute(
                "UPDATE sessions SET last_activity_at = ?, ended_at = ?, payload = ? WHERE id = ?",
                (
                    session.last_activity_at,
                    session.ended_at,
                    self._encrypt_model(session, aad=_aad("sessions", session.id)),
                    session.id,
                ),
            )

    def _keep_stored(
        self,
        database: sqlite3.Connection,
        session: SessionRecord,
        *,
        preserve_reflection: bool = False,
    ) -> bool:
        """Carry over what another process stored since this session was read.

        A turn or a consolidation writes back the session it read earlier. Without this, a
        forget landing in between would be undone and its story summarized after all, a stale
        turn would reopen a session another process closed, and an empty/deferred close would
        wipe an already-committed reflection. Returns ``True`` if a committed stored reflection
        was preserved over an empty close.
        """
        row = database.execute(
            "SELECT payload FROM sessions WHERE id = ?", (session.id,)
        ).fetchone()
        if row is None:
            return False
        stored = self._decrypt_model(row[0], SessionRecord, aad=_aad("sessions", session.id))
        if stored.reflection_withheld:
            session.reflection_withheld = True
        preserved_reflection = (
            preserve_reflection
            and bool(stored.ended_at)
            and _has_session_reflection(stored)
            and not session.summary
        )
        if stored.ended_at and (not session.ended_at or preserved_reflection):
            for field_name in (
                "ended_at",
                "last_activity_at",
                "end_reason",
                "consolidation_error",
                "summary",
                *SESSION_REFLECTION_LIST_FIELDS,
            ):
                setattr(session, field_name, getattr(stored, field_name))
            return preserved_reflection
        return False

    def close_session(
        self,
        session: SessionRecord,
        *,
        summary: str = "",
        themes: list[str] | None = None,
        user_defined_concerns: list[str] | None = None,
        meaningful_changes: list[str] | None = None,
        interventions_discussed: list[str] | None = None,
        tried: list[str] | None = None,
        outcomes: list[str] | None = None,
        unwanted_effects: list[str] | None = None,
        process_feedback: list[str] | None = None,
        support_choices: list[str] | None = None,
        open_questions: list[str] | None = None,
        risk_notes: list[str] | None = None,
        consolidation_error: str | None = None,
        end_reason: SessionEndReason | None = None,
        summarized_round_ids: Iterable[int] = (),
        now: datetime | None = None,
    ) -> SessionRecord:
        """Close a session with its reflection.

        ``summarized_round_ids`` are the rounds the reflection was written from. If a forget or
        correction excluded any of them since, the reflection may carry that content, so it is
        dropped. Rounds excluded before it was written were never shown to the model.
        """
        session.ended_at = _iso(now)
        session.last_activity_at = session.ended_at
        session.summary = summary
        session.themes = themes or []
        session.user_defined_concerns = user_defined_concerns or []
        session.meaningful_changes = meaningful_changes or []
        session.interventions_discussed = interventions_discussed or []
        session.tried = tried or []
        session.outcomes = outcomes or []
        session.unwanted_effects = unwanted_effects or []
        session.process_feedback = process_feedback or []
        session.support_choices = support_choices or []
        session.open_questions = open_questions or []
        session.risk_notes = risk_notes or []
        session.consolidation_error = consolidation_error
        session.end_reason = end_reason
        with self.transaction(), self._connect() as database:
            preserved = self._keep_stored(database, session, preserve_reflection=True)
            if session.reflection_withheld or (
                not preserved and bool(set(summarized_round_ids) & self._excluded_round_ids())
            ):
                _clear_session_reflection(session)
            self.save_session(session)
        return session

    def list_sessions(self, limit: int | None = None) -> list[SessionRecord]:
        sql = "SELECT id, payload FROM sessions ORDER BY started_at DESC"
        parameters: tuple[int, ...] = ()
        if limit is not None:
            sql += " LIMIT ?"
            parameters = (limit,)
        with self._connect() as database:
            rows = database.execute(sql, parameters).fetchall()
        return [
            self._decrypt_model(payload, SessionRecord, aad=_aad("sessions", session_id))
            for session_id, payload in rows
        ]

    def save_turn(
        self,
        session: SessionRecord,
        user_text: str,
        assistant_text: str,
        model_messages: list[ModelMessage],
        now: datetime | None = None,
        *,
        turn_metadata: dict[str, object] | None = None,
    ) -> int:
        timestamp = _iso(now)
        session.last_activity_at = timestamp
        assistant_payload: dict[str, object] = {
            "content": assistant_text,
            "model_messages": json.loads(ModelMessagesTypeAdapter.dump_json(model_messages)),
        }
        if turn_metadata:
            assistant_payload["turn_metadata"] = turn_metadata
        with self.transaction(), self._connect() as database:
            cursor = database.execute(
                "INSERT INTO messages(session_id, role, created_at, payload) "
                "VALUES (?, 'user', ?, ?)",
                (session.id, timestamp, b""),
            )
            if cursor.lastrowid is None:
                raise RuntimeError("SQLite did not return an ID for the inserted user message.")
            user_message_id = cursor.lastrowid
            database.execute(
                "UPDATE messages SET payload = ? WHERE id = ?",
                (
                    self._encrypt_json(
                        {"content": user_text}, aad=_aad("messages", user_message_id, "user")
                    ),
                    user_message_id,
                ),
            )
            assistant_cursor = database.execute(
                "INSERT INTO messages(session_id, role, created_at, payload) "
                "VALUES (?, 'assistant', ?, ?)",
                (session.id, timestamp, b""),
            )
            if assistant_cursor.lastrowid is None:
                raise RuntimeError(
                    "SQLite did not return an ID for the inserted assistant message."
                )
            assistant_message_id = assistant_cursor.lastrowid
            database.execute(
                "UPDATE messages SET payload = ? WHERE id = ?",
                (
                    self._encrypt_json(
                        assistant_payload, aad=_aad("messages", assistant_message_id, "assistant")
                    ),
                    assistant_message_id,
                ),
            )
            self._keep_stored(database, session)
            database.execute(
                "UPDATE sessions SET last_activity_at = ?, payload = ? WHERE id = ?",
                (
                    timestamp,
                    self._encrypt_model(session, aad=_aad("sessions", session.id)),
                    session.id,
                ),
            )
        return user_message_id

    def load_session_history(self, session_id: str, limit: int | None = None) -> list[ModelMessage]:
        sql = (
            "SELECT id, payload FROM messages WHERE session_id = ? AND role = 'assistant' "
            "ORDER BY id DESC"
        )
        parameters: tuple[str, int] | tuple[str] = (session_id,)
        if limit is not None:
            sql += " LIMIT ?"
            parameters = (session_id, limit)
        with self._connect() as database:
            rows = database.execute(sql, parameters).fetchall()
        groups = [
            ModelMessagesTypeAdapter.validate_python(
                self._decrypt_json(payload, aad=_aad("messages", message_id, "assistant")).get(
                    "model_messages", []
                )
            )
            for message_id, payload in reversed(rows)
        ]
        if limit is None:
            return [message for group in groups for message in group]
        selected: list[list[ModelMessage]] = []
        used = 0
        for group in reversed(groups):
            if selected and used + len(group) > limit:
                break
            if len(group) <= limit:
                selected.append(group)
                used += len(group)
        return [message for group in reversed(selected) for message in group]

    def session_messages(self, session_id: str, turn_limit: int = 50) -> list[tuple[str, str]]:
        if turn_limit < 1:
            raise ValueError("Turn limit must be positive.")
        with self._connect() as database:
            rows = database.execute(
                "SELECT id, role, payload FROM messages WHERE session_id = ? "
                "ORDER BY id DESC LIMIT ?",
                (session_id, turn_limit * 2),
            ).fetchall()
        return [
            (
                role,
                self._decrypt_json(payload, aad=_aad("messages", message_id, role)).get(
                    "content", ""
                ),
            )
            for message_id, role, payload in reversed(rows)
        ]

    def session_transcript(self, session_id: str, limit_chars: int | None = None) -> str:
        with self._connect() as database:
            rows = database.execute(
                "SELECT id, role, payload FROM messages WHERE session_id = ? ORDER BY id",
                (session_id,),
            ).fetchall()
        lines = [
            f"{role}: "
            f"{self._decrypt_json(payload, aad=_aad('messages', mid, role)).get('content', '')}"
            for mid, role, payload in rows
        ]
        if limit_chars is None:
            return "\n".join(lines)
        turns = ["\n".join(lines[index : index + 2]) for index in range(0, len(lines), 2)]
        selected: list[str] = []
        used = 0
        for turn in reversed(turns):
            if selected and used + len(turn) + 1 > limit_chars:
                break
            if len(turn) <= limit_chars:
                selected.append(turn)
                used += len(turn) + 1
        return "\n".join(reversed(selected))

    def add_user_reports(
        self,
        reports: list[UserReport],
        evidence_message_id: int,
        evidence_text: str,
        now: datetime | None = None,
    ) -> list[MemoryItem]:
        if len(reports) > 2:
            raise ValueError("At most two user reports may be recorded per turn.")
        saved: list[MemoryItem] = []
        existing = self.list_claims(include_inactive=True)
        for report in reports:
            if report.merge_into_id and not any(
                item.id == report.merge_into_id
                and item.lifecycle is ClaimLifecycle.ACTIVE
                and item.origin is ClaimOrigin.USER_STATEMENT
                and item.kind is report.kind
                for item in existing
            ):
                raise ValueError("A merge target must be an active compatible user report.")
            quote = _normalized(report.evidence_quote)
            if not _supported_quote(quote, evidence_text):
                raise ValueError("A user report requires an exact quote from the current message.")
            if not quote_keeps_clause_polarity(quote, evidence_text):
                raise ValueError(
                    "A user report may not quote across the negation that qualified it."
                )
            if report.kind not in {MemoryKind.PREFERENCE, MemoryKind.PATTERN}:
                raise ValueError("A user report must be a preference or a pattern.")
            content = _normalized(report.content)
            _require_grounded_paraphrase(content, quote, "a user report")
            _require_quoted_aliases(report.aliases, evidence_text)
            if report.valid_from is not None:
                observed = self._message_time(evidence_message_id)
                _require_quoted_time(
                    report.valid_from,
                    evidence_text,
                    datetime.fromisoformat(observed) if observed else now or _now(),
                )
            duplicate = next(
                (
                    item
                    for item in existing
                    if item.lifecycle is ClaimLifecycle.ACTIVE
                    and item.origin is ClaimOrigin.USER_STATEMENT
                    and item.kind is report.kind
                    and (
                        item.id == report.merge_into_id
                        or item.content.casefold() == content.casefold()
                        # Matching on content alone is sound because a restatement reuses the
                        # words of its quote. Matching on the shared quote instead would merge
                        # two distinct claims drawn from one sentence, and would swallow a user
                        # re-asserting wording they had previously corrected.
                        or _near_duplicate(item.content, content)
                    )
                ),
                None,
            )
            timestamp = _iso(now)
            evidence = EvidenceRef(
                message_id=evidence_message_id,
                quote=quote,
                relation=EvidenceRelation.SUPPORTS,
                quality=_evidence_quality(content, quote),
                recorded_at=timestamp,
            )
            if duplicate:
                duplicate.last_seen_at = timestamp
                if evidence_message_id not in {item.message_id for item in duplicate.evidence}:
                    # Quality describes the record this evidence lands on, which keeps its own
                    # existing content, not the incoming report's wording.
                    duplicate.evidence.append(
                        evidence.model_copy(
                            update={"quality": _evidence_quality(duplicate.content, quote)}
                        )
                    )
                duplicate.aliases = list(dict.fromkeys([*duplicate.aliases, *report.aliases]))[:5]
                duplicate.valid_from = duplicate.valid_from or report.valid_from
                duplicate.about_others = duplicate.about_others or report.about_others
                self._save_claim(duplicate)
                saved.append(duplicate)
                continue
            item = MemoryItem(
                id=uuid4().hex[:12],
                kind=report.kind,
                content=content,
                origin=ClaimOrigin.USER_STATEMENT,
                fit=ClaimFit.NOT_APPLICABLE,
                lifecycle=ClaimLifecycle.ACTIVE,
                evidence=[evidence],
                aliases=report.aliases,
                first_seen_at=timestamp,
                last_seen_at=timestamp,
                observed_at=self._message_time(evidence_message_id) or timestamp,
                valid_from=report.valid_from,
                about_others=report.about_others,
            )
            for other in existing:
                if (
                    other.lifecycle is ClaimLifecycle.ACTIVE
                    and other.kind is item.kind
                    and _claims_conflict(other.content, item.content)
                ):
                    item.conflict_ids.append(other.id)
                    other.conflict_ids = list(dict.fromkeys([*other.conflict_ids, item.id]))
                    self._save_claim(other)
            self._save_claim(item)
            existing.append(item)
            saved.append(item)
        return saved

    def add_hypothesis(
        self,
        content: str,
        *,
        linked_claim_ids: list[str],
        evidence_message_ids: list[int],
        aliases: list[str] | None = None,
        evidence_message_id: int | None = None,
        evidence_quote: str | None = None,
        evidence_text: str | None = None,
        now: datetime | None = None,
    ) -> MemoryItem:
        content = _normalized(content)
        if not content:
            raise ValueError("Hypothesis cannot be empty.")
        active = {item.id: item for item in self.list_claims()}
        if set(linked_claim_ids) - set(active):
            raise ValueError("Hypothesis links must reference available active claims.")
        _require_quoted_aliases(aliases or [], evidence_text)
        timestamp = _iso(now)
        evidence = [
            reference.model_copy(update={"relation": EvidenceRelation.SUPPORTS})
            for item_id in linked_claim_ids
            for reference in _current_support(active[item_id])
            # No message IDs means every current evidence of the linked claims supports it.
            if not evidence_message_ids or reference.message_id in evidence_message_ids
        ]
        if evidence_message_id is not None and evidence_quote and evidence_text:
            if not _supported_quote(evidence_quote, evidence_text):
                raise ValueError("A hypothesis quote must come from the current message.")
            if not quote_keeps_clause_polarity(evidence_quote, evidence_text):
                raise ValueError(
                    "A hypothesis may not quote across the negation that qualified it."
                )
            evidence.append(
                EvidenceRef(
                    message_id=evidence_message_id,
                    quote=_normalized(evidence_quote),
                    relation=EvidenceRelation.SUPPORTS,
                    quality=EvidenceQuality.EXACT_QUOTE,
                    recorded_at=timestamp,
                )
            )
        if not evidence:
            raise ValueError(
                "Hypothesis evidence must resolve to linked claims or an exact current quote."
            )
        duplicate = next(
            (
                item
                for item in active.values()
                if item.origin is ClaimOrigin.AGENT_HYPOTHESIS
                and item.lifecycle is ClaimLifecycle.ACTIVE
                and _near_duplicate(item.content, content)
            ),
            None,
        )
        if duplicate:
            duplicate.last_seen_at = timestamp
            duplicate.linked_claim_ids = list(
                dict.fromkeys([*duplicate.linked_claim_ids, *linked_claim_ids])
            )[:10]
            self._save_claim(duplicate)
            return duplicate
        item = MemoryItem(
            id=uuid4().hex[:12],
            kind=MemoryKind.HYPOTHESIS,
            content=content,
            origin=ClaimOrigin.AGENT_HYPOTHESIS,
            fit=ClaimFit.NOT_REVIEWED,
            lifecycle=ClaimLifecycle.ACTIVE,
            evidence=evidence,
            aliases=aliases or [],
            linked_claim_ids=linked_claim_ids,
            first_seen_at=timestamp,
            last_seen_at=timestamp,
            observed_at=(
                self._message_time(evidence_message_id) if evidence_message_id is not None else None
            )
            or timestamp,
        )
        self._save_claim(item)
        return item

    def correct_claim(
        self,
        correction: ClaimCorrection,
        evidence_message_id: int,
        evidence_text: str,
        now: datetime | None = None,
    ) -> MemoryItem:
        with self.transaction():
            self._discard_telegram_output()
            item = self._get_claim(correction.memory_id)
            if item.lifecycle is not ClaimLifecycle.ACTIVE:
                raise ValueError("Only an active claim can be corrected.")
            if correction.replacement_quote and item.origin is ClaimOrigin.AGENT_HYPOTHESIS:
                raise ValueError(
                    "An agent hypothesis cannot become a user statement through correction; "
                    "review it or supersede it without a replacement."
                )
            if not _supported_quote(correction.correction_quote, evidence_text):
                raise ValueError("A correction requires an exact current-message quote.")
            if correction.replacement_quote and not _supported_quote(
                correction.replacement_quote, evidence_text
            ):
                raise ValueError("A replacement requires an exact current-message quote.")
            # The correction path needs this most of all: a replacement mined out of its negation
            # writes the inversion straight into the claim it was meant to fix.
            for quoted, label in (
                (correction.correction_quote, "correction"),
                (correction.replacement_quote, "replacement"),
            ):
                if quoted and not quote_keeps_clause_polarity(quoted, evidence_text):
                    raise ValueError(
                        f"A {label} may not quote across the negation that qualified it."
                    )
            timestamp = _iso(now)
            old = item.content
            # A restated claim carries wording that differs from its content, so the quotes that
            # supported the superseded content must be retired with it. Otherwise the corrected
            # wording keeps returning through retrieval and derived text.
            # Merged duplicates match by casefold, so a supporting quote can differ from the old
            # content only in case; it is retired too, and only the replacement is kept.
            replacement_wording = _normalized(correction.replacement_quote or "").casefold()
            superseded_quotes = list(
                dict.fromkeys(
                    reference.quote
                    for reference in item.evidence
                    if reference.quote
                    and reference.relation is EvidenceRelation.SUPPORTS
                    and reference.quote.casefold() != replacement_wording
                    and reference.quote != old
                )
            )
            relation = (
                EvidenceRelation.CORRECTS
                if correction.replacement_quote
                else EvidenceRelation.CONTRADICTS
            )
            item.evidence.append(
                EvidenceRef(
                    message_id=evidence_message_id,
                    quote=_normalized(correction.correction_quote),
                    relation=relation,
                    quality=EvidenceQuality.EXACT_QUOTE,
                    recorded_at=timestamp,
                )
            )
            if correction.replacement_quote:
                item.evidence.append(
                    EvidenceRef(
                        message_id=evidence_message_id,
                        quote=_normalized(correction.replacement_quote),
                        relation=EvidenceRelation.CORRECTS,
                        quality=EvidenceQuality.EXACT_QUOTE,
                        recorded_at=timestamp,
                    )
                )
            item.superseded_content.extend([old, *superseded_quotes])
            item.aliases = []
            item.last_seen_at = timestamp
            item.last_reviewed_at = timestamp
            item.superseded_at = timestamp
            if correction.replacement_quote:
                item.content = _normalized(correction.replacement_quote)
                item.origin = ClaimOrigin.USER_STATEMENT
                item.fit = ClaimFit.NOT_APPLICABLE
                # The replacement is a new observation, and the old date described the old claim.
                item.observed_at = self._message_time(evidence_message_id) or timestamp
                item.valid_from = None
            else:
                item.lifecycle = ClaimLifecycle.SUPERSEDED
                item.conflict_ids = []
            self._save_claim(item)
            self._delete_semantic_entities("claim", [item.id])
            self._delete_semantic_entities(
                "round", [str(reference.message_id) for reference in item.evidence]
            )
            self._rebuild_claim_conflicts()
            self._refresh_formulation_links()
            replacement = item.content if correction.replacement_quote else ""
            # Longest first: replacing the shorter stored content before the longer quote it was
            # drawn from would fragment the derived text and leave the quote unmatchable.
            for wording in sorted({old, *superseded_quotes}, key=len, reverse=True):
                self._invalidate_derived_text(wording, replacement)
            # A later round that repeats the superseded wording would bring it straight back as an
            # excerpt, although it is not the claim's evidence. Exclude the correcting turn itself
            # so negating the old wording does not suppress the user's correction.
            self._forget_rounds(
                self._rounds_carrying(
                    [old, *superseded_quotes], exclude_round_ids={evidence_message_id}
                )
                | {
                    reference.message_id
                    for reference in item.evidence
                    if reference.relation is EvidenceRelation.SUPPORTS
                    and reference.message_id != evidence_message_id
                }
            )
            self._bump_cache_generation(clear_queries=True)
            self._clear_pending_hypothesis(item.id)
            return item

    def review_hypotheses(
        self,
        reviews: list[HypothesisReview],
        evidence_message_id: int,
        evidence_text: str,
        now: datetime | None = None,
    ) -> tuple[list[MemoryItem], list[MemoryItem]]:
        # One transaction, so a review from the CLI cannot interleave with a turn's writes.
        with self.transaction():
            return self._review_hypotheses(reviews, evidence_message_id, evidence_text, now)

    def _review_hypotheses(
        self,
        reviews: list[HypothesisReview],
        evidence_message_id: int,
        evidence_text: str,
        now: datetime | None,
    ) -> tuple[list[MemoryItem], list[MemoryItem]]:
        ids = [review.memory_id for review in reviews]
        if len(ids) != len(set(ids)):
            raise ValueError("Each hypothesis needs a separate review.")
        reviewed: list[MemoryItem] = []
        accepted_reports: list[MemoryItem] = []
        for review in reviews:
            if review.fit in {ClaimFit.NOT_APPLICABLE, ClaimFit.NOT_REVIEWED}:
                raise ValueError("A hypothesis review requires an explicit fit result.")
            if not _supported_quote(review.evidence_quote, evidence_text):
                raise ValueError("Each hypothesis review requires its own exact evidence quote.")
            if review.accepted_wording_quote and not _supported_quote(
                review.accepted_wording_quote, evidence_text
            ):
                raise ValueError("Accepted wording must be an exact current-message quote.")
            for quoted, label in (
                (review.evidence_quote, "review"),
                (review.accepted_wording_quote, "accepted wording"),
            ):
                if quoted and not quote_keeps_clause_polarity(quoted, evidence_text):
                    raise ValueError(
                        f"A {label} quote may not cross the negation that qualified it."
                    )
            item = self._get_claim(review.memory_id)
            if (
                item.origin is not ClaimOrigin.AGENT_HYPOTHESIS
                or item.lifecycle is not ClaimLifecycle.ACTIVE
            ):
                raise ValueError("Only an active agent hypothesis can be reviewed.")
            timestamp = _iso(now)
            item.fit = review.fit
            item.last_reviewed_at = timestamp
            item.last_seen_at = timestamp
            item.evidence.append(
                EvidenceRef(
                    message_id=evidence_message_id,
                    quote=_normalized(review.evidence_quote),
                    relation=EvidenceRelation.REVIEWS,
                    quality=EvidenceQuality.EXACT_QUOTE,
                    recorded_at=timestamp,
                )
            )
            self._save_claim(item)
            reviewed.append(item)
            if review.fit is ClaimFit.PARTLY_FITS and review.accepted_wording_quote:
                accepted_reports.extend(
                    self.add_user_reports(
                        [
                            UserReport(
                                kind=MemoryKind.PATTERN,
                                content=review.accepted_wording_quote,
                                evidence_quote=review.accepted_wording_quote,
                            )
                        ],
                        evidence_message_id,
                        evidence_text,
                        now,
                    )
                )
            self._clear_pending_hypothesis(item.id)
        self._refresh_formulation_links()
        return reviewed, accepted_reports

    def forget_claim(self, item_id: str, now: datetime | None = None) -> MemoryItem:
        with self.transaction():
            self._discard_telegram_output()
            return self._forget_claim(self._get_claim(item_id), now)

    def _forget_claim(
        self,
        item: MemoryItem,
        now: datetime | None,
        *,
        exclude_round_ids: set[int] | frozenset[int] = frozenset(),
    ) -> MemoryItem:
        item.lifecycle = ClaimLifecycle.ARCHIVED
        item.conflict_ids = []
        item.last_seen_at = _iso(now)
        self._save_claim(item)
        self._delete_semantic_entities("claim", [item.id])
        self._rebuild_claim_conflicts()
        self._refresh_formulation_links()
        # Derived text quotes what the user actually wrote, which for a restated claim is not
        # the stored content, so forgetting has to reach both. Longest first, or removing the
        # shorter content leaves the longer quote unmatchable.
        wordings = {item.content, *(ref.quote for ref in item.evidence if ref.quote)}
        for wording in sorted(wordings, key=len, reverse=True):
            self._invalidate_derived_text(wording, "", forgotten_id=item.id)
        rounds_to_forget = (
            {reference.message_id for reference in item.evidence}
            | self._rounds_carrying(wordings, exclude_round_ids=exclude_round_ids)
        ) - set(exclude_round_ids)
        self._forget_rounds(rounds_to_forget)
        self._forget_choices_and_preferences(wordings)
        self._bump_cache_generation(clear_queries=True)
        self._clear_pending_hypothesis(item.id)
        return item

    def _forget_choices_and_preferences(self, wordings: Iterable[str]) -> None:
        """Delete support choices and process preferences that repeat forgotten wording."""

        def carried(*texts: str | None) -> bool:
            return any(
                _carries(wording, text) or _carries(text, wording)
                for wording in wordings
                for text in texts
                if text
            )

        self._delete_preferences(
            [
                item.id
                for item in self.list_process_preferences()
                if carried(item.content, item.evidence.quote)
            ]
        )
        self._delete_support_choices(
            [
                item.id
                for item in self.list_support_choices()
                if carried(item.content, item.evidence.quote, item.barrier, item.preference)
            ]
        )

    def _delete_preferences(self, ids: list[str]) -> None:
        with self._connect() as database:
            database.executemany(
                "DELETE FROM process_preferences WHERE id = ?", ((item,) for item in ids)
            )
        self._delete_semantic_entities("preference", ids)

    def _delete_support_choices(self, ids: list[str]) -> None:
        with self._connect() as database:
            database.executemany(
                "DELETE FROM support_choices WHERE id = ?", ((item,) for item in ids)
            )
        self._delete_semantic_entities("support", ids)

    def has_user_quote(self, quote: str, *, before_id: int | None = None) -> bool:
        """Whether an archived user message contains this exact wording."""
        sql = "SELECT id, payload FROM messages WHERE role = 'user'"
        parameters: tuple[int, ...] = ()
        if before_id is not None:
            sql += " AND id < ?"
            parameters = (before_id,)
        with self._connect() as database:
            rows = database.execute(sql, parameters).fetchall()
        return any(
            _supported_quote(
                quote,
                self._decrypt_json(payload, aad=_aad("messages", message_id, "user")).get(
                    "content", ""
                ),
            )
            for message_id, payload in rows
        )

    def preview_forget_matches(
        self,
        quotes: Sequence[str] = (),
        *,
        round_ids: list[int] | None = None,
        topic_terms: list[str] | None = None,
        before_id: int | None = None,
    ) -> dict[str, int]:
        """Read-only preview of how many rounds, claims, and sessions a forget call would hit."""
        wordings = [_normalized(quote) for quote in quotes if _normalized(quote)]
        terms = list(dict.fromkeys(_normalized(t) for t in (topic_terms or []) if _normalized(t)))
        excluded = self._excluded_round_ids()
        refs = [
            ref
            for ref in self._round_refs()
            if ref.id not in excluded and (before_id is None or ref.id < before_id)
        ]
        ref_by_id = {ref.id: ref for ref in refs}
        explicit_ids = {rid for rid in (round_ids or []) if rid in ref_by_id}
        matched_rounds = set(explicit_ids)
        valid_wordings = [
            wording
            for wording in wordings
            if len(re.findall(r"\w+", wording)) >= MIN_FORGET_QUOTE_WORDS
        ]
        if valid_wordings or terms:
            for item in self._decrypt_rounds(refs):
                if any(
                    _carries(wording, item.user) or _carries(wording, item.assistant)
                    for wording in valid_wordings
                ) or any(
                    _matches_topic_term(term, item.user)
                    or _matches_topic_term(term, item.assistant)
                    for term in terms
                ):
                    matched_rounds.add(item.id)
        matched_claims = [
            item
            for item in self.list_claims()
            if self._claim_matches_forget(item, valid_wordings, terms, matched_rounds)
        ]
        claim_round_ids = {
            ref.message_id
            for item in matched_claims
            for ref in item.evidence
            if ref.message_id in ref_by_id
        }
        all_rounds = matched_rounds | claim_round_ids
        affected_sessions = {ref_by_id[rid].session_id for rid in all_rounds if rid in ref_by_id}
        if terms:
            for session in self.list_sessions():
                session_text = " ".join([session.summary, *_reflection_values(session)])
                if any(_matches_topic_term(term, session_text) for term in terms):
                    affected_sessions.add(session.id)
        return {
            "matching_rounds": len(all_rounds),
            "matching_claims": len(matched_claims),
            "matching_sessions": len(affected_sessions),
        }

    def forget_content(
        self,
        quotes: list[str],
        request_quote: str,
        evidence_message_id: int,
        evidence_text: str,
        now: datetime | None = None,
        *,
        keep_request_round: bool = False,
        round_ids: list[int] | None = None,
        topic_terms: list[str] | None = None,
    ) -> dict[str, object]:
        """Forget archived content the user asked about, whether or not it ever became a claim.

        Each quote must be exact wording from an earlier user message, and the request itself an
        exact quote of the current one, so a refusal cannot be mined into a request. Optional
        ``round_ids`` and ``topic_terms`` extend forgetting to sibling rounds and multi-session
        stories; when not a detail correction (``keep_request_round=False``), suppressed topic
        terms and anchor embeddings are persisted encrypted in ``state`` so synonym or sibling
        rounds stay hidden during retrieval. The archive itself is kept until local deletion.

        ``keep_request_round`` is for a correction of a concrete detail: the earlier wording is
        retired the same way, but the correcting message stays retrievable.
        """
        if not _supported_quote(request_quote, evidence_text):
            raise ValueError("A forget request requires an exact current-message quote.")
        if not quote_keeps_clause_polarity(request_quote, evidence_text):
            raise ValueError(
                "A forget request may not quote across the negation that qualified it."
            )
        wordings = [_normalized(quote) for quote in quotes if _normalized(quote)]
        if len(wordings) > MAX_FORGET_QUOTES:
            raise ValueError(f"Forget at most {MAX_FORGET_QUOTES} quotes in one call.")
        for wording in wordings:
            if len(re.findall(r"\w+", wording)) < MIN_FORGET_QUOTE_WORDS:
                raise ValueError(
                    f"Each quote to forget needs at least {MIN_FORGET_QUOTE_WORDS} words."
                )
            if not self.has_user_quote(wording, before_id=evidence_message_id):
                raise ValueError("Each quote to forget must come from an earlier user message.")
        cleaned_terms = list(
            dict.fromkeys(_normalized(term) for term in (topic_terms or []) if _normalized(term))
        )
        for term in cleaned_terms:
            if len(term) < 2 or not _tokens(term):
                raise ValueError("Each topic term to forget must name a concrete word or phrase.")
            if not (
                _supported_quote(term, evidence_text)
                or self.has_user_quote(term, before_id=evidence_message_id)
            ):
                raise ValueError(
                    "Each topic term to forget must come from this request or an earlier user "
                    "message."
                )
        prior_refs = {ref.id: ref for ref in self._round_refs() if ref.id < evidence_message_id}
        explicit_round_ids = list(dict.fromkeys(round_ids or []))
        for rid in explicit_round_ids:
            if rid not in prior_refs:
                raise ValueError("Each round ID to forget must reference an earlier user message.")
        if not wordings and not explicit_round_ids and not cleaned_terms:
            raise ValueError("Name at least one quote to forget.")

        with self.transaction():
            # Not counted as a discard: this turn's own reply is queued after it and must not be
            # mistaken for a view rendered before a deletion.
            self._discard_telegram_output(count=False)
            exclude = frozenset({evidence_message_id}) if keep_request_round else frozenset()
            term_rounds = (
                self._rounds_matching_terms(cleaned_terms, before_id=evidence_message_id)
                if cleaned_terms
                else set()
            )
            rounds = (
                self._rounds_carrying(wordings, exclude_round_ids=exclude)
                | set(explicit_round_ids)
                | term_rounds
            )
            if not keep_request_round:
                rounds.add(evidence_message_id)
            else:
                rounds.discard(evidence_message_id)
            forgotten = [
                item
                for item in self.list_claims()
                if self._claim_matches_forget(item, wordings, cleaned_terms, rounds)
            ]
            # Anchor texts for semantic defense-in-depth: embed only the forgotten wordings and
            # topic terms (not full multi-topic user messages), bounded to records at or before
            # this request so voluntary future revisits are not silently hidden.
            if not keep_request_round:
                anchor_texts: list[str] = [*wordings, *cleaned_terms]
                self._record_forgotten_topics(
                    cleaned_terms,
                    anchor_texts,
                    before_message_id=evidence_message_id,
                    before_at=self._message_time(evidence_message_id) or _iso(now),
                )
            # Identify and clear sessions whose reflection mentions any forgotten topic term BEFORE
            # derived-text invalidation strips the matching snippets from summaries.
            term_matched_sessions: set[str] = set()
            if cleaned_terms:
                for session in self.list_sessions():
                    session_text = " ".join([session.summary, *_reflection_values(session)])
                    if any(_matches_topic_term(term, session_text) for term in cleaned_terms):
                        if session.ended_at:
                            _clear_session_reflection(session)
                            self._delete_semantic_entities("session", [session.id])
                        else:
                            session.reflection_withheld = True
                        self.save_session(session)
                        term_matched_sessions.add(session.id)
            for item in forgotten:
                self._forget_claim(item, now, exclude_round_ids=exclude)
            for wording in sorted(wordings, key=len, reverse=True):
                self._invalidate_derived_text(wording, "")
            if cleaned_terms:
                self._invalidate_derived_terms(cleaned_terms)
                self._forget_choices_and_preferences_by_terms(cleaned_terms)
            self._forget_choices_and_preferences(wordings)
            affected_sessions = self._forget_rounds(rounds) | term_matched_sessions
            self._bump_cache_generation(clear_queries=True)
        return {
            "rounds": len(rounds),
            "claims": [item.id for item in forgotten],
            "matching_rounds": len(rounds),
            "matching_claims": len(forgotten),
            "matching_sessions": len(affected_sessions),
            "topic_terms": cleaned_terms,
        }

    def _claim_matches_forget(
        self,
        item: MemoryItem,
        wordings: Sequence[str],
        terms: Sequence[str],
        round_ids: set[int],
    ) -> bool:
        texts = [item.content, *item.aliases, *(ref.quote for ref in item.evidence if ref.quote)]
        if any(
            _carries(wording, text) or _carries(text, wording)
            for wording in wordings
            for text in texts
        ):
            return True
        if terms and any(_matches_topic_term(term, text) for term in terms for text in texts):
            return True
        return any(ref.message_id in round_ids for ref in item.evidence)

    def _rounds_matching_terms(
        self, terms: Sequence[str], *, before_id: int | None = None
    ) -> set[int]:
        if not terms:
            return set()
        refs = [ref for ref in self._round_refs() if before_id is None or ref.id < before_id]
        return {
            item.id
            for item in self._decrypt_rounds(refs)
            if any(
                _matches_topic_term(term, item.user) or _matches_topic_term(term, item.assistant)
                for term in terms
            )
        }

    def _load_forgotten_topics(self) -> _ForgottenTopicsState:
        payload = self._read_state("forgotten_topics")
        return (
            _ForgottenTopicsState()
            if payload is None
            else _ForgottenTopicsState.model_validate_json(payload)
        )

    def _record_forgotten_topics(
        self,
        terms: Sequence[str],
        anchor_texts: Sequence[str],
        *,
        before_message_id: int | None = None,
        before_at: str | None = None,
    ) -> None:
        state = self._load_forgotten_topics()
        changed = False
        if not state.entries and (state.terms or state.anchors):
            # Preserve pre-cutoff legacy tombstones as unbounded entries before appending new ones.
            state.entries.append(
                _ForgottenTopicEntry(
                    terms=list(state.terms),
                    anchors={model: list(values) for model, values in state.anchors.items()},
                    before_message_id=None,
                    before_at=None,
                )
            )
            changed = True
        existing_folded = {term.casefold() for term in state.terms}
        entry_terms: list[str] = []
        entry_terms_folded: set[str] = set()
        for term in terms:
            folded = term.casefold()
            if folded not in entry_terms_folded:
                entry_terms.append(term)
                entry_terms_folded.add(folded)
            if folded not in existing_folded:
                state.terms.append(term)
                existing_folded.add(folded)
                changed = True
        unique_anchors = list(dict.fromkeys(_normalized(text) for text in anchor_texts if text))
        entry_anchors: dict[str, list[str]] = {}
        if unique_anchors and self._embedder is not None and self._embedding_model:
            try:
                embeddings = self._embedder.embed_documents_sync(unique_anchors).embeddings
            except Exception:
                embeddings = []
            model_anchors = state.anchors.setdefault(self._embedding_model, [])
            existing_b64 = set(model_anchors)
            encoded_for_entry: list[str] = []
            for vector in embeddings:
                unit = _unit(vector)
                if unit is None:
                    continue
                encoded = base64.b64encode(unit.astype("<f2").tobytes()).decode("ascii")
                if encoded not in encoded_for_entry:
                    encoded_for_entry.append(encoded)
                if encoded not in existing_b64:
                    model_anchors.append(encoded)
                    existing_b64.add(encoded)
                    changed = True
            if encoded_for_entry:
                entry_anchors[self._embedding_model] = encoded_for_entry
        if entry_terms or entry_anchors:
            state.entries.append(
                _ForgottenTopicEntry(
                    terms=entry_terms,
                    anchors=entry_anchors,
                    before_message_id=before_message_id,
                    before_at=before_at,
                )
            )
            changed = True
        if changed:
            self._write_state("forgotten_topics", state.model_dump_json().encode())

    def _decode_anchor_matrix(self, anchors_by_model: dict[str, list[str]]) -> np.ndarray | None:
        if not self._embedding_model:
            return None
        encoded_list = anchors_by_model.get(self._embedding_model, [])
        if not encoded_list:
            return None
        vectors: list[np.ndarray] = []
        for encoded in encoded_list:
            with suppress(Exception):
                raw = base64.b64decode(encoded)
                unit = _unit(np.frombuffer(raw, dtype="<f2").astype(np.float32))
                if unit is not None:
                    vectors.append(unit)
        if not vectors:
            return None
        dim = vectors[0].size
        aligned = [vec for vec in vectors if vec.size == dim]
        if not aligned:
            return None
        return np.vstack(aligned).astype(np.float32)

    def _forgotten_filter(self) -> _ForgottenFilter:
        state = self._load_forgotten_topics()
        entries = list(state.entries)
        if not entries and (state.terms or state.anchors):
            entries = [
                _ForgottenTopicEntry(
                    terms=list(state.terms),
                    anchors=state.anchors,
                    before_message_id=None,
                    before_at=None,
                )
            ]
        rules: list[_ForgottenRule] = []
        for entry in entries:
            matrix = self._decode_anchor_matrix(entry.anchors)
            if not entry.terms and matrix is None:
                continue
            rules.append(
                _ForgottenRule(
                    terms=tuple(entry.terms),
                    anchors=matrix,
                    before_message_id=entry.before_message_id,
                    before_at=entry.before_at,
                )
            )
        return _ForgottenFilter(rules=tuple(rules))

    def _forget_choices_and_preferences_by_terms(self, terms: Sequence[str]) -> None:
        def matched(*texts: str | None) -> bool:
            return any(_matches_topic_term(term, text) for term in terms for text in texts if text)

        self._delete_preferences(
            [
                item.id
                for item in self.list_process_preferences()
                if matched(item.content, item.evidence.quote)
            ]
        )
        self._delete_support_choices(
            [
                item.id
                for item in self.list_support_choices()
                if matched(item.content, item.evidence.quote, item.barrier, item.preference)
            ]
        )

    def _invalidate_derived_terms(self, terms: Sequence[str]) -> None:
        formulation = self.load_formulation()
        for field_name in ("accepted_focus", "proposed_focus"):
            value = getattr(formulation, field_name)
            if value and any(_matches_topic_term(term, value) for term in terms):
                setattr(formulation, field_name, None)
        self._save_formulation(formulation)
        stopped: set[str] = set()
        rewritten: dict[str, list[str]] = {"intervention": [], "session": []}
        for intervention in self.list_interventions():
            before = intervention.model_dump()
            for field_name in (
                "description",
                "prediction",
                "planned_for",
                "if_then_plan",
                "context",
                "outcome",
                "user_appraisal",
                "unwanted_effects",
                "follow_up_information",
            ):
                value = getattr(intervention, field_name)
                if value and any(_matches_topic_term(term, value) for term in terms):
                    setattr(intervention, field_name, None)
            if not intervention.description:
                intervention.description = "Content removed by user request."
                intervention.state = InterventionState.STOPPED
                stopped.add(intervention.id)
            if intervention.model_dump() != before:
                rewritten["intervention"].append(intervention.id)
            self._save_intervention(intervention)
        for session in self.list_sessions():
            before = session.model_dump()
            if session.summary and _matches_any_term(terms, session.summary):
                session.summary = ""
            for field_name in SESSION_REFLECTION_LIST_FIELDS:
                setattr(
                    session,
                    field_name,
                    [
                        value
                        for value in getattr(session, field_name)
                        if not any(_matches_topic_term(term, value) for term in terms)
                    ],
                )
            if session.model_dump() != before:
                rewritten["session"].append(session.id)
            self.save_session(session)
        for entity_type, ids in rewritten.items():
            self._delete_semantic_entities(entity_type, ids)
        if stopped:
            app = self.load_app_state()
            if app.pending_intervention_id in stopped:
                app.pending_intervention_id = None
                self.save_app_state(app)

    def _forget_rounds(self, round_ids: set[int]) -> set[str]:
        """Suppress rounds and every reflection that may paraphrase them."""
        self._suppress_rounds(round_ids)
        session_ids = {item.session_id for item in self._round_refs() if item.id in round_ids}
        for session in self.list_sessions():
            if session.id not in session_ids:
                continue
            if session.ended_at:
                _clear_session_reflection(session)
                self._delete_semantic_entities("session", [session.id])
            else:
                session.reflection_withheld = True
            self.save_session(session)
        return session_ids

    def reflection_withheld(self, session_id: str) -> bool:
        with self._connect() as database:
            row = database.execute(
                "SELECT payload FROM sessions WHERE id = ?", (session_id,)
            ).fetchone()
        return (
            row is not None
            and self._decrypt_model(
                row[0], SessionRecord, aad=_aad("sessions", session_id)
            ).reflection_withheld
        )

    def list_claims(self, include_inactive: bool = False) -> list[MemoryItem]:
        sql = "SELECT id, payload FROM memory_items"
        parameters: tuple[str, ...] = ()
        if not include_inactive:
            sql += " WHERE lifecycle = ?"
            parameters = (ClaimLifecycle.ACTIVE.value,)
        sql += " ORDER BY last_seen_at DESC"
        with self._connect() as database:
            rows = database.execute(sql, parameters).fetchall()
        return [
            self._decrypt_model(payload, MemoryItem, aad=_aad("memory_items", item_id))
            for item_id, payload in rows
        ]

    def claims_as_of(self, moment: datetime) -> list[MemoryItem]:
        """Claims the store held as true at ``moment``: observed by then, not yet superseded.

        A corrected claim's current wording counts from the correction, which resets
        ``observed_at``; its earlier wording is not reconstructed. Forgotten claims never count.
        An inspection query only: retrieval never returns superseded wording.
        """
        return [
            item
            for item in self.list_claims(include_inactive=True)
            if item.lifecycle is not ClaimLifecycle.ARCHIVED
            and datetime.fromisoformat(item.observed_at or item.first_seen_at) <= moment
            and (
                item.lifecycle is ClaimLifecycle.ACTIVE
                or (
                    item.superseded_at is not None
                    and moment < datetime.fromisoformat(item.superseded_at)
                )
            )
        ]

    def record_process_preference(
        self,
        content: str,
        evidence_quote: str,
        evidence_message_id: int,
        evidence_text: str,
        now: datetime | None = None,
    ) -> ProcessPreference:
        if not _supported_quote(evidence_quote, evidence_text):
            raise ValueError("Process feedback requires an exact evidence quote.")
        if not quote_keeps_clause_polarity(evidence_quote, evidence_text):
            raise ValueError(
                "Process feedback may not quote across the negation that qualified it."
            )
        _require_grounded_paraphrase(content, evidence_quote, "a process preference")
        timestamp = _iso(now)
        existing = next(
            (
                item
                for item in self.list_process_preferences()
                if _near_duplicate(item.content, content)
            ),
            None,
        )
        if existing:
            existing.updated_at = timestamp
            self._save_process_preference(existing)
            return existing
        item = ProcessPreference(
            id=uuid4().hex[:12],
            content=_normalized(content),
            evidence=EvidenceRef(
                message_id=evidence_message_id,
                quote=_normalized(evidence_quote),
                relation=EvidenceRelation.SUPPORTS,
                quality=_evidence_quality(content, evidence_quote),
                recorded_at=timestamp,
            ),
            created_at=timestamp,
            updated_at=timestamp,
        )
        self._save_process_preference(item)
        return item

    def list_process_preferences(self) -> list[ProcessPreference]:
        with self._connect() as database:
            rows = database.execute(
                "SELECT id, payload FROM process_preferences ORDER BY updated_at DESC"
            ).fetchall()
        return [
            self._decrypt_model(
                payload, ProcessPreference, aad=_aad("process_preferences", item_id)
            )
            for item_id, payload in rows
        ]

    def record_support_choice(
        self,
        content: str,
        evidence_quote: str,
        evidence_message_id: int,
        evidence_text: str,
        *,
        barrier: str | None = None,
        preference: str | None = None,
        now: datetime | None = None,
    ) -> SupportChoice:
        if not _supported_quote(evidence_quote, evidence_text):
            raise ValueError("A support choice requires exact evidence.")
        if not quote_keeps_clause_polarity(evidence_quote, evidence_text):
            raise ValueError(
                "A support choice may not quote across the negation that qualified it."
            )
        _require_grounded_paraphrase(content, evidence_quote, "a support choice")
        if barrier and not _supported_quote(barrier, evidence_text):
            raise ValueError("A support barrier requires exact evidence.")
        if preference and not _supported_quote(preference, evidence_text):
            raise ValueError("A support preference requires exact evidence.")
        for quoted, label in ((barrier, "barrier"), (preference, "preference")):
            if quoted and not quote_keeps_clause_polarity(quoted, evidence_text):
                raise ValueError(
                    f"A support {label} may not quote across the negation that qualified it."
                )
        timestamp = _iso(now)
        item = SupportChoice(
            id=uuid4().hex[:12],
            content=_normalized(content),
            evidence=EvidenceRef(
                message_id=evidence_message_id,
                quote=_normalized(evidence_quote),
                relation=EvidenceRelation.SUPPORTS,
                quality=_evidence_quality(content, evidence_quote),
                recorded_at=timestamp,
            ),
            barrier=_normalized(barrier) if barrier else None,
            preference=_normalized(preference) if preference else None,
            created_at=timestamp,
            updated_at=timestamp,
        )
        self._save_support_choice(item)
        return item

    def list_support_choices(self) -> list[SupportChoice]:
        with self._connect() as database:
            rows = database.execute(
                "SELECT id, payload FROM support_choices ORDER BY updated_at DESC"
            ).fetchall()
        return [
            self._decrypt_model(payload, SupportChoice, aad=_aad("support_choices", item_id))
            for item_id, payload in rows
        ]

    def create_intervention(
        self,
        *,
        skill: str,
        description: str,
        state: InterventionState,
        linked_claim_ids: list[str],
        evidence_message_id: int,
        consent_quote: str | None = None,
        evidence_text: str | None = None,
        prediction: str | None = None,
        planned_for: str | None = None,
        if_then_plan: str | None = None,
        context: str | None = None,
        follow_up_information: str | None = None,
        now: datetime | None = None,
    ) -> InterventionRecord:
        if state not in {InterventionState.OFFERED, InterventionState.AGREED}:
            raise ValueError("A new intervention must be offered or agreed.")
        _require_consent_quote(consent_quote, evidence_text)
        if self.similar_active_intervention(skill, description) is not None:
            raise ValueError("Update the existing similar intervention instead of duplicating it.")
        timestamp = _iso(now)
        active_ids = {item.id for item in self.list_claims()}
        record = InterventionRecord(
            id=uuid4().hex[:12],
            skill=skill,
            description=_normalized(description),
            linked_claim_ids=[item for item in linked_claim_ids if item in active_ids][:5],
            state=state,
            offered_at=timestamp,
            consent_evidence=(
                EvidenceRef(
                    message_id=evidence_message_id,
                    quote=_normalized(consent_quote),
                    relation=EvidenceRelation.SUPPORTS,
                    quality=EvidenceQuality.EXACT_QUOTE,
                    recorded_at=timestamp,
                )
                if consent_quote
                else None
            ),
            evidence_message_ids=[evidence_message_id],
            prediction=_normalized(prediction) if prediction else None,
            planned_for=_normalized(planned_for) if planned_for else None,
            if_then_plan=_normalized(if_then_plan) if if_then_plan else None,
            context=_normalized(context) if context else None,
            follow_up_information=(
                _normalized(follow_up_information) if follow_up_information else None
            ),
            updated_at=timestamp,
        )
        self._save_intervention(record)
        return record

    def update_intervention(
        self,
        record_id: str,
        *,
        state: InterventionState,
        evidence_message_id: int,
        description: str | None = None,
        linked_claim_ids: list[str] | None = None,
        consent_quote: str | None = None,
        evidence_text: str | None = None,
        prediction: str | None = None,
        planned_for: str | None = None,
        if_then_plan: str | None = None,
        context: str | None = None,
        outcome: str | None = None,
        user_appraisal: str | None = None,
        unwanted_effects: str | None = None,
        decision: InterventionDecision | None = None,
        follow_up_information: str | None = None,
        now: datetime | None = None,
    ) -> InterventionRecord:
        record = self._get_intervention(record_id)
        if not valid_intervention_transition(record.state, state):
            raise ValueError(f"Invalid intervention transition: {record.state} -> {state}")
        _require_consent_quote(consent_quote, evidence_text)
        record.state = state
        for field_name, value in (
            ("description", description),
            ("prediction", prediction),
            ("planned_for", planned_for),
            ("if_then_plan", if_then_plan),
            ("context", context),
            ("outcome", outcome),
            ("user_appraisal", user_appraisal),
            ("unwanted_effects", unwanted_effects),
            ("follow_up_information", follow_up_information),
        ):
            if value:
                setattr(record, field_name, _normalized(value))
        if linked_claim_ids is not None:
            active_ids = {item.id for item in self.list_claims()}
            record.linked_claim_ids = [item for item in linked_claim_ids if item in active_ids][:5]
        # The agreement quote stays the record's consent; later updates add their message to
        # its evidence instead of replacing what the person agreed to.
        if consent_quote and (record.consent_evidence is None or state is InterventionState.AGREED):
            record.consent_evidence = EvidenceRef(
                message_id=evidence_message_id,
                quote=_normalized(consent_quote),
                relation=EvidenceRelation.REVIEWS,
                quality=EvidenceQuality.EXACT_QUOTE,
                recorded_at=_iso(now),
            )
        if decision:
            record.decision = decision
        if evidence_message_id not in record.evidence_message_ids:
            record.evidence_message_ids.append(evidence_message_id)
        record.updated_at = _iso(now)
        self._save_intervention(record)
        return record

    def similar_active_intervention(
        self, skill: str, description: str
    ) -> InterventionRecord | None:
        return next(
            (
                item
                for item in self.list_interventions(active_only=True)
                if item.skill == skill and _near_duplicate(item.description, description)
            ),
            None,
        )

    def list_interventions(self, active_only: bool = False) -> list[InterventionRecord]:
        sql = "SELECT id, payload FROM interventions"
        parameters: tuple[str, ...] = ()
        if active_only:
            sql += " WHERE state IN (?, ?, ?, ?)"
            parameters = (
                InterventionState.OFFERED.value,
                InterventionState.AGREED.value,
                InterventionState.TRIED.value,
                InterventionState.NOT_TRIED.value,
            )
        sql += " ORDER BY updated_at DESC"
        with self._connect() as database:
            rows = database.execute(sql, parameters).fetchall()
        return [
            self._decrypt_model(payload, InterventionRecord, aad=_aad("interventions", record_id))
            for record_id, payload in rows
        ]

    def retrieve_case_context(
        self,
        query: str,
        *,
        allow_index_write: bool = True,
        now: datetime | None = None,
        follow_up_before: str | None = None,
        since: str | None = None,
        until: str | None = None,
        session_id: str | None = None,
        broad: bool = False,
    ) -> CaseContextResult:
        """Bounded case data for one query.

        ``follow_up_before`` is the start of a session on its first turn: experiments the person
        agreed to before it and has not reported on are then listed in ``follow_up_due``.
        Optional ``since``/``until`` filter by ISO timestamp range, ``session_id`` drills into
        non-excluded rounds of one session, and ``broad=True`` widens session-spread coverage.
        """
        current = now or _now()
        since_dt = _parse_time_bound(since, end_of_day=False) if since else None
        until_dt = _parse_time_bound(until, end_of_day=True) if until else None
        if not self._ephemeral:
            policy = self.load_app_state().retention_policy
            if policy != RetentionPolicy():
                self.apply_retention(policy)
        # One query embedding serves every entity type in this retrieval.
        query_vector = self._query_vector(query)
        query_entities = _named_tokens(query)
        forgotten = self._forgotten_filter()

        claims = self.list_claims()
        claim_texts = {item.id: " ".join([item.content, *item.aliases]) for item in claims}
        claim_hashes = {
            entity_id: self._content_hash(text) for entity_id, text in claim_texts.items()
        }
        semantic_scores = self._semantic_scores(
            query_vector,
            "claim",
            claim_hashes,
            lambda ids: {entity_id: claim_texts[entity_id] for entity_id in ids},
            allow_index_write=allow_index_write,
        )
        if query_vector is None and forgotten.has_anchors:
            self._load_indexed_vectors("claim", claim_hashes)
        app_state = self.load_app_state()
        pending_hypothesis_id = app_state.pending_hypothesis_id
        formulation = self.load_formulation()
        formulation_fields: dict[str, list[str]] = {}
        for field_name, ids in formulation.evidence.items():
            for item_id in ids:
                formulation_fields.setdefault(item_id, []).append(field_name)
        linked = {
            item.id: item
            for item in self.list_claims(include_inactive=True)
            if item.superseded_content
        }

        visible_claims: list[MemoryItem] = []
        for item in claims:
            if forgotten.active and self._is_claim_forgotten(
                item, claim_texts[item.id], claim_hashes[item.id], forgotten
            ):
                continue
            pinned = item.id == pending_hypothesis_id or bool(item.conflict_ids)
            if (
                not pinned
                and (since_dt is not None or until_dt is not None)
                and not _time_range_overlaps(
                    item.observed_at or item.first_seen_at,
                    item.last_seen_at,
                    since_dt,
                    until_dt,
                )
            ):
                continue
            visible_claims.append(item)

        claim_bm25, claim_matched, claim_dfs, claim_total = _bm25_scores(
            query, {item.id: _token_list(claim_texts[item.id]) for item in visible_claims}
        )
        claim_bm25_pass = {
            item.id
            for item in visible_claims
            if _bm25_passes(
                claim_bm25.get(item.id, 0.0),
                claim_matched.get(item.id, set()),
                claim_dfs,
                claim_total,
                query_entities,
            )
        }
        claim_rrf = _fuse_rrf(
            [item.id for item in visible_claims],
            semantic_scores,
            claim_bm25,
            bm25_eligible=claim_bm25_pass if query_vector is not None else None,
            timestamps={item.id: item.last_seen_at for item in visible_claims},
            now=current,
        )

        ranked: list[ContextClaim] = []
        for index, item in enumerate(visible_claims):
            semantic = semantic_scores.get(item.id)
            bm25 = claim_bm25.get(item.id, 0.0)
            lexical = min(bm25 / 5.0, 1.0) if bm25 > 0 else 0.0
            stale = _is_stale_hypothesis(item, current)
            pinned = item.id == pending_hypothesis_id or bool(item.conflict_ids)
            relevant = (
                pinned
                or item.id in claim_bm25_pass
                or (semantic is not None and semantic >= MIN_SEMANTIC_RELEVANCE)
            )
            if not relevant:
                continue
            # A hypothesis carries quotes copied from its linked claims, which a later correction
            # of those claims supersedes.
            superseded = {
                wording.casefold()
                for source in [item, *(linked[i] for i in item.linked_claim_ids if i in linked)]
                for wording in source.superseded_content
            }
            ranked.append(
                ContextClaim(
                    id=item.id,
                    kind=item.kind,
                    content=item.content,
                    origin=item.origin,
                    fit=item.fit,
                    lifecycle=item.lifecycle,
                    evidence=[
                        reference
                        for reference in item.evidence
                        if (reference.quote or "").casefold() not in superseded
                    ],
                    first_seen_at=item.first_seen_at,
                    last_seen_at=item.last_seen_at,
                    last_reviewed_at=item.last_reviewed_at,
                    observed_at=item.observed_at,
                    valid_from=item.valid_from,
                    about_others=item.about_others,
                    formulation_fields=formulation_fields.get(item.id, []),
                    conflict_ids=item.conflict_ids,
                    semantic_relevance=semantic,
                    lexical_relevance=lexical,
                    recency_rank=index,
                    stale=stale,
                )
            )
        ranked.sort(
            key=lambda item: (
                item.id == pending_hypothesis_id,
                bool(item.conflict_ids),
                claim_rrf.get(item.id, 0.0),
                item.last_seen_at,
            ),
            reverse=True,
        )
        rejected = [
            item
            for item in ranked
            if item.origin is ClaimOrigin.AGENT_HYPOTHESIS and item.fit is ClaimFit.DOES_NOT_FIT
        ]
        ranked = [item for item in ranked if item not in rejected]
        user_reports = [item for item in ranked if item.origin is ClaimOrigin.USER_STATEMENT][:15]
        hypotheses = [
            item
            for item in ranked
            if item.origin is ClaimOrigin.AGENT_HYPOTHESIS
            and (
                not item.stale
                or item.id == pending_hypothesis_id
                or _context_claim_score(item) >= 0.5
                or item.id in claim_bm25_pass
            )
        ][:8]
        visible = {item.id: item for item in [*user_reports, *hypotheses]}
        for item in list(visible.values()):
            for conflict_id in item.conflict_ids:
                if conflict_id in visible:
                    continue
                conflict = next((value for value in ranked if value.id == conflict_id), None)
                if conflict:
                    visible[conflict_id] = conflict
                    (
                        user_reports
                        if conflict.origin is ClaimOrigin.USER_STATEMENT
                        else hypotheses
                    ).append(conflict)
        conflicts = []
        seen_pairs: set[tuple[str, str]] = set()
        for item in visible.values():
            for other_id in item.conflict_ids:
                pair = (min(item.id, other_id), max(item.id, other_id))
                if pair in seen_pairs or other_id not in visible:
                    continue
                seen_pairs.add(pair)
                conflicts.append(
                    ClaimConflict(
                        claim_ids=list(pair),
                        claims=[visible[pair[0]], visible[pair[1]]],
                    )
                )
        # Claims are index keys that point back to the rounds they came from: a matching claim
        # lifts its own evidence rounds even when the round text itself scores lower.
        claim_round_scores: dict[int, float] = {}
        for item in ranked:
            boost = claim_rrf.get(item.id, 0.0)
            for reference in item.evidence:
                claim_round_scores[reference.message_id] = max(
                    claim_round_scores.get(reference.message_id, 0.0), boost
                )
        active_session = self.active_session()
        prior_cutoff = follow_up_before or (
            active_session.started_at if active_session is not None else None
        )
        all_active_interventions = self.list_interventions(active_only=True)
        intervention_texts = {
            item.id: _intervention_text(item) for item in all_active_interventions
        }
        intervention_hashes = {
            entity_id: self._content_hash(text) for entity_id, text in intervention_texts.items()
        }
        intervention_scores = self._semantic_scores(
            query_vector,
            "intervention",
            intervention_hashes,
            lambda ids: {entity_id: intervention_texts[entity_id] for entity_id in ids},
            allow_index_write=allow_index_write,
        )
        if query_vector is None and forgotten.has_anchors:
            self._load_indexed_vectors("intervention", intervention_hashes)
        visible_interventions = [
            item
            for item in all_active_interventions
            if not (
                forgotten.active
                and self._is_intervention_forgotten(
                    item, intervention_texts[item.id], intervention_hashes[item.id], forgotten
                )
            )
        ]
        unreviewed_prior_agreed = (
            [
                item.id
                for item in visible_interventions
                if item.state is InterventionState.AGREED
                and not item.outcome
                and item.updated_at < prior_cutoff
            ][:3]
            if prior_cutoff
            else []
        )
        follow_up_due = unreviewed_prior_agreed if follow_up_before else []
        interventions = self._relevant_interventions(
            query,
            query_vector,
            app_state.pending_intervention_id,
            allow_index_write=allow_index_write,
            pinned=set(unreviewed_prior_agreed),
            query_entities=query_entities,
            forgotten=forgotten,
            items=visible_interventions,
            scores=intervention_scores,
            now=current,
        )
        interventions.sort(
            key=lambda item: (item.id not in follow_up_due, item.id not in unreviewed_prior_agreed)
        )
        session_limit = BROAD_SESSION_LIMIT if broad else DEFAULT_SESSION_LIMIT
        excerpt_limit = (
            BROAD_EXCERPT_LIMIT if (broad or session_id is not None) else DEFAULT_EXCERPT_LIMIT
        )
        latest, sessions = self._relevant_sessions(
            query,
            query_vector,
            allow_index_write=allow_index_write,
            since_dt=since_dt,
            until_dt=until_dt,
            session_id=session_id,
            query_entities=query_entities,
            forgotten=forgotten,
            now=current,
        )
        excerpts = self._relevant_excerpts(
            query,
            query_vector,
            claim_round_scores,
            allow_index_write=allow_index_write,
            since_dt=since_dt,
            until_dt=until_dt,
            session_id=session_id,
            broad=broad,
            limit=excerpt_limit,
            query_entities=query_entities,
            forgotten=forgotten,
            now=current,
        )
        support_choices = self._relevant_support_choices(
            query,
            query_vector,
            allow_index_write=allow_index_write,
            query_entities=query_entities,
            forgotten=forgotten,
            now=current,
        )
        raw_preferences = self.list_process_preferences()
        pref_texts = {item.id: item.content for item in raw_preferences}
        pref_hashes = {
            entity_id: self._content_hash(text) for entity_id, text in pref_texts.items()
        }
        preference_scores = self._semantic_scores(
            query_vector,
            "preference",
            pref_hashes,
            lambda ids: {entity_id: pref_texts[entity_id] for entity_id in ids},
            allow_index_write=allow_index_write,
        )
        if query_vector is None and forgotten.has_anchors:
            self._load_indexed_vectors("preference", pref_hashes)
        preferences = [
            item
            for item in raw_preferences
            if not (
                forgotten.active
                and self._is_preference_forgotten(item, pref_hashes[item.id], forgotten)
            )
        ]
        pref_bm25, _, _, _ = _bm25_scores(
            query, {item.id: _token_list(item.content) for item in preferences}
        )
        pref_rrf = _fuse_rrf(
            [item.id for item in preferences],
            preference_scores,
            pref_bm25,
            timestamps={item.id: item.updated_at for item in preferences},
            now=current,
        )
        # Ranked by relevance to the turn, newest first among equals, rather than by recency alone.
        preferences.sort(
            key=lambda item: (pref_rrf.get(item.id, 0.0), item.updated_at),
            reverse=True,
        )
        return CaseContextResult(
            today=current.date().isoformat(),
            latest_session=latest,
            elapsed_since_latest_session=(
                _elapsed(current - datetime.fromisoformat(latest.ended_at))
                if latest is not None and latest.ended_at
                else None
            ),
            accepted_focus=formulation.accepted_focus,
            proposed_focus=formulation.proposed_focus,
            user_reports=user_reports[:20],
            hypotheses=hypotheses[:10],
            rejected_hypotheses=rejected[:5],
            conflicts=conflicts[:5],
            relevant_sessions=sessions[:session_limit],
            active_interventions=interventions[:5],
            follow_up_due=follow_up_due,
            process_preferences=[
                ContextPreference(
                    id=item.id,
                    content=item.content,
                    evidence=item.evidence,
                    updated_at=item.updated_at,
                    semantic_relevance=preference_scores.get(item.id),
                )
                for item in preferences[:10]
            ],
            support_choices=support_choices[:10],
            relevant_excerpts=excerpts[:excerpt_limit],
        )

    def _relevant_support_choices(
        self,
        query: str,
        query_vector: np.ndarray | None,
        *,
        allow_index_write: bool,
        query_entities: set[str] | None = None,
        forgotten: _ForgottenFilter | None = None,
        now: datetime | None = None,
    ) -> list[ContextSupportChoice]:
        active_filter = forgotten or _ForgottenFilter()
        raw_items = self.list_support_choices()
        texts = {item.id: _support_text(item) for item in raw_items}
        hashes = {entity_id: self._content_hash(text) for entity_id, text in texts.items()}
        scores = self._semantic_scores(
            query_vector,
            "support",
            hashes,
            lambda ids: {entity_id: texts[entity_id] for entity_id in ids},
            allow_index_write=allow_index_write,
        )
        if query_vector is None and active_filter.has_anchors:
            self._load_indexed_vectors("support", hashes)
        items = [
            item
            for item in raw_items
            if not (
                active_filter.active
                and self._is_support_forgotten(item, texts[item.id], hashes[item.id], active_filter)
            )
        ]
        bm25, matched, dfs, total = _bm25_scores(
            query, {item.id: _token_list(texts[item.id]) for item in items}
        )
        entities = query_entities if query_entities is not None else _named_tokens(query)
        bm25_pass = {
            item.id
            for item in items
            if _bm25_passes(
                bm25.get(item.id, 0.0), matched.get(item.id, set()), dfs, total, entities
            )
        }
        rrf = _fuse_rrf(
            [item.id for item in items],
            scores,
            bm25,
            bm25_eligible=bm25_pass if query_vector is not None else None,
            timestamps={item.id: item.updated_at for item in items},
            now=now or _now(),
        )
        ranked = sorted(
            items,
            key=lambda item: (rrf.get(item.id, 0.0), item.updated_at),
            reverse=True,
        )
        return [
            ContextSupportChoice.model_validate(item, from_attributes=True)
            for item in ranked
            if item.id in bm25_pass or scores.get(item.id, 0.0) >= MIN_SEMANTIC_RELEVANCE
        ]

    def _relevant_interventions(
        self,
        query: str,
        query_vector: np.ndarray | None,
        pending_id: str | None,
        *,
        allow_index_write: bool,
        pinned: set[str] | None = None,
        query_entities: set[str] | None = None,
        forgotten: _ForgottenFilter | None = None,
        items: list[InterventionRecord] | None = None,
        scores: dict[str, float] | None = None,
        now: datetime | None = None,
    ) -> list[ContextIntervention]:
        active_filter = forgotten or _ForgottenFilter()
        if items is None:
            raw_items = self.list_interventions(active_only=True)
            texts = {item.id: _intervention_text(item) for item in raw_items}
            hashes = {entity_id: self._content_hash(text) for entity_id, text in texts.items()}
            if scores is None:
                scores = self._semantic_scores(
                    query_vector,
                    "intervention",
                    hashes,
                    lambda ids: {entity_id: texts[entity_id] for entity_id in ids},
                    allow_index_write=allow_index_write,
                )
            if query_vector is None and active_filter.has_anchors:
                self._load_indexed_vectors("intervention", hashes)
            items = [
                item
                for item in raw_items
                if not (
                    active_filter.active
                    and self._is_intervention_forgotten(
                        item, texts[item.id], hashes[item.id], active_filter
                    )
                )
            ]
        else:
            texts = {item.id: _intervention_text(item) for item in items}
            if scores is None:
                scores = self._semantic_text_scores(
                    query_vector, "intervention", texts, allow_index_write=allow_index_write
                )
        bm25, matched, dfs, total = _bm25_scores(
            query, {item.id: _token_list(texts[item.id]) for item in items}
        )
        entities = query_entities if query_entities is not None else _named_tokens(query)
        bm25_pass = {
            item.id
            for item in items
            if _bm25_passes(
                bm25.get(item.id, 0.0), matched.get(item.id, set()), dfs, total, entities
            )
        }
        rrf = _fuse_rrf(
            [item.id for item in items],
            scores,
            bm25,
            bm25_eligible=bm25_pass if query_vector is not None else None,
            timestamps={item.id: item.updated_at for item in items},
            now=now or _now(),
        )
        pinned_ids = pinned or set()
        items = sorted(
            items,
            key=lambda item: (
                item.id == pending_id,
                item.id in pinned_ids,
                rrf.get(item.id, 0.0),
                item.updated_at,
            ),
            reverse=True,
        )
        return [
            ContextIntervention(
                id=item.id,
                skill=item.skill,
                description=item.description,
                state=item.state,
                prediction=item.prediction,
                planned_for=item.planned_for,
                if_then_plan=item.if_then_plan,
                outcome=item.outcome,
                user_appraisal=item.user_appraisal,
                unwanted_effects=item.unwanted_effects,
                decision=item.decision,
                follow_up_information=item.follow_up_information,
                offered_at=item.offered_at,
                updated_at=item.updated_at,
                semantic_relevance=scores.get(item.id),
            )
            for item in items
            if item.id == pending_id
            or item.id in pinned_ids
            or item.id in bm25_pass
            or scores.get(item.id, 0.0) >= MIN_SEMANTIC_RELEVANCE
            or item.unwanted_effects is not None
        ]

    def _relevant_sessions(
        self,
        query: str,
        query_vector: np.ndarray | None,
        *,
        allow_index_write: bool,
        since_dt: datetime | None = None,
        until_dt: datetime | None = None,
        session_id: str | None = None,
        query_entities: set[str] | None = None,
        forgotten: _ForgottenFilter | None = None,
        now: datetime | None = None,
    ) -> tuple[ContextSession | None, list[ContextSession]]:
        """Return the most recent closed session, always, and the relevant earlier ones.

        Recency and relevance are separate questions: the long-gap check and "last time" both
        need the session that actually came last, whatever the current message is about.
        """
        active_filter = forgotten or _ForgottenFilter()
        closed = [item for item in self.list_sessions() if item.ended_at]
        latest = max(closed, key=lambda item: item.ended_at or "", default=None)
        all_texts = {item.id: _session_text(item) for item in closed}
        all_hashes = {entity_id: self._content_hash(text) for entity_id, text in all_texts.items()}
        earlier_hashes = {item.id: all_hashes[item.id] for item in closed if item is not latest}
        scores = self._semantic_scores(
            query_vector,
            "session",
            earlier_hashes,
            lambda ids: {entity_id: all_texts[entity_id] for entity_id in ids},
            allow_index_write=allow_index_write,
        )
        if query_vector is None and active_filter.has_anchors:
            self._load_indexed_vectors("session", all_hashes)
        session_max_ids = self._session_max_message_ids() if active_filter.active else {}
        forgotten_cache: dict[str, bool] = {}

        def _is_forgotten_session(item: SessionRecord) -> bool:
            if not active_filter.active:
                return False
            cached = forgotten_cache.get(item.id)
            if cached is None:
                cached = self._is_session_forgotten(
                    item, all_texts[item.id], all_hashes[item.id], session_max_ids, active_filter
                )
                forgotten_cache[item.id] = cached
            return cached

        latest_context: ContextSession | None = None
        if latest is not None:
            if _is_forgotten_session(latest):
                cleared = latest.model_copy(deep=True)
                _clear_session_reflection(cleared)
                latest_context = _context_session(cleared, None)
            else:
                latest_context = _context_session(latest, None)

        if session_id is not None:
            target = next((item for item in closed if item.id == session_id), None)
            if target is None or _is_forgotten_session(target):
                return latest_context, []
            return latest_context, [_context_session(target, scores.get(target.id))]

        sessions = [
            item
            for item in closed
            if item is not latest
            and not _is_forgotten_session(item)
            and (
                (since_dt is None and until_dt is None)
                or _time_range_overlaps(
                    item.started_at, item.ended_at or item.last_activity_at, since_dt, until_dt
                )
            )
        ]
        bm25, matched, dfs, total = _bm25_scores(
            query, {item.id: _token_list(all_texts[item.id]) for item in sessions}
        )
        entities = query_entities if query_entities is not None else _named_tokens(query)
        bm25_pass = {
            item.id
            for item in sessions
            if _bm25_passes(
                bm25.get(item.id, 0.0), matched.get(item.id, set()), dfs, total, entities
            )
        }
        rrf = _fuse_rrf(
            [item.id for item in sessions],
            scores,
            bm25,
            bm25_eligible=bm25_pass if query_vector is not None else None,
            timestamps={item.id: item.ended_at or item.last_activity_at for item in sessions},
            now=now or _now(),
        )
        sessions.sort(
            key=lambda item: (rrf.get(item.id, 0.0), item.ended_at or ""),
            reverse=True,
        )
        selected = [
            item
            for item in sessions
            if item.id in bm25_pass or scores.get(item.id, 0.0) >= MIN_SEMANTIC_RELEVANCE
        ]
        if not selected and (since_dt is not None or until_dt is not None):
            selected = sorted(sessions, key=lambda item: item.ended_at or "", reverse=True)
        return (
            latest_context,
            [_context_session(item, scores.get(item.id)) for item in selected],
        )

    def _sync_round_token_index(self, refs: dict[int, _RoundRef]) -> None:
        """Keep the in-RAM inverted BM25 token index aligned with active (non-excluded) rounds."""
        with self._cache_lock:
            generation = self._cache_generation
            stale = [
                round_id
                for round_id, ts in list(self._round_token_index.doc_timestamps.items())
                if round_id not in refs or refs[round_id].created_at != ts
            ]
            for round_id in stale:
                self._round_token_index.remove(round_id)
            missing = [
                ref
                for round_id, ref in refs.items()
                if round_id not in self._round_token_index.doc_tfs
            ]
        if not missing:
            return
        decrypted = list(self._decrypt_rounds(missing))
        with self._cache_lock:
            if self._cache_generation != generation:
                return
            for item in decrypted:
                if item.id in refs and refs[item.id].created_at == item.created_at:
                    self._round_token_index.put(item.id, item.created_at, _token_list(item.text))

    def _session_max_message_ids(self) -> dict[str, int]:
        with self._connect() as database:
            rows = database.execute(
                "SELECT session_id, MAX(id) FROM messages GROUP BY session_id"
            ).fetchall()
        return {str(session_id): int(max_id) for session_id, max_id in rows if max_id is not None}

    def _entity_exceeds_anchors(
        self,
        entity_type: str,
        entity_id: str,
        text: str,
        content_hash: str,
        anchors: np.ndarray | None,
        *,
        extra_texts: Sequence[str] = (),
    ) -> bool:
        if anchors is None:
            return False
        vec: np.ndarray | None = None
        with self._cache_lock:
            table = self._vector_tables.get(entity_type)
            if table is not None and table.hashes.get(entity_id) == content_hash:
                vec = table.vector(entity_id)
        if vec is not None and vec.size == anchors.shape[1]:
            if float((anchors @ vec).max()) >= FORGOTTEN_ANCHOR_CEILING:
                return True
        elif text.strip() and self._exceeds_forgotten_anchors(text, anchors):
            return True
        for extra in extra_texts:
            if extra.strip() and self._exceeds_forgotten_anchors(extra, anchors):
                return True
        return False

    def _is_claim_forgotten(
        self,
        item: MemoryItem,
        claim_text: str,
        claim_hash: str,
        forgotten: _ForgottenFilter,
    ) -> bool:
        message_id = max((ref.message_id for ref in item.evidence), default=None)
        full_text = " ".join(
            [item.content, *item.aliases, *(ref.quote or "" for ref in item.evidence)]
        )
        if forgotten.matches_terms(full_text, message_id=message_id, timestamp=item.last_seen_at):
            return True
        anchors = forgotten.applicable_anchors(message_id=message_id, timestamp=item.last_seen_at)
        if anchors is None:
            return False
        folded_main = _normalized(claim_text).casefold()
        extra_quotes = list(
            dict.fromkeys(
                ref.quote
                for ref in item.evidence
                if ref.quote and _normalized(ref.quote).casefold() != folded_main
            )
        )
        return self._entity_exceeds_anchors(
            "claim",
            item.id,
            claim_text,
            claim_hash,
            anchors,
            extra_texts=extra_quotes,
        )

    def _is_session_forgotten(
        self,
        item: SessionRecord,
        session_text: str,
        session_hash: str,
        session_max_ids: dict[str, int],
        forgotten: _ForgottenFilter,
    ) -> bool:
        if not session_text.strip():
            return False
        message_id = session_max_ids.get(item.id)
        timestamp = item.ended_at or item.last_activity_at
        if forgotten.matches_terms(session_text, message_id=message_id, timestamp=timestamp):
            return True
        anchors = forgotten.applicable_anchors(message_id=message_id, timestamp=timestamp)
        return self._entity_exceeds_anchors("session", item.id, session_text, session_hash, anchors)

    def _is_intervention_forgotten(
        self,
        item: InterventionRecord,
        intervention_text: str,
        intervention_hash: str,
        forgotten: _ForgottenFilter,
    ) -> bool:
        message_id = max(item.evidence_message_ids, default=None)
        consent_quote = item.consent_evidence.quote if item.consent_evidence else None
        full_text = " ".join(part for part in (intervention_text, consent_quote) if part)
        if forgotten.matches_terms(full_text, message_id=message_id, timestamp=item.updated_at):
            return True
        anchors = forgotten.applicable_anchors(message_id=message_id, timestamp=item.updated_at)
        extra = (
            [consent_quote]
            if consent_quote
            and _normalized(consent_quote).casefold() != _normalized(intervention_text).casefold()
            else ()
        )
        return self._entity_exceeds_anchors(
            "intervention",
            item.id,
            intervention_text,
            intervention_hash,
            anchors,
            extra_texts=extra,
        )

    def _is_preference_forgotten(
        self,
        item: ProcessPreference,
        pref_hash: str,
        forgotten: _ForgottenFilter,
    ) -> bool:
        quote = item.evidence.quote
        full_text = " ".join(part for part in (item.content, quote) if part)
        if forgotten.matches_terms(
            full_text, message_id=item.evidence.message_id, timestamp=item.updated_at
        ):
            return True
        anchors = forgotten.applicable_anchors(
            message_id=item.evidence.message_id, timestamp=item.updated_at
        )
        extra = (
            [quote]
            if quote and _normalized(quote).casefold() != _normalized(item.content).casefold()
            else ()
        )
        return self._entity_exceeds_anchors(
            "preference",
            item.id,
            item.content,
            pref_hash,
            anchors,
            extra_texts=extra,
        )

    def _is_support_forgotten(
        self,
        item: SupportChoice,
        support_text: str,
        support_hash: str,
        forgotten: _ForgottenFilter,
    ) -> bool:
        quote = item.evidence.quote
        full_text = " ".join(part for part in (support_text, quote) if part)
        if forgotten.matches_terms(
            full_text, message_id=item.evidence.message_id, timestamp=item.updated_at
        ):
            return True
        anchors = forgotten.applicable_anchors(
            message_id=item.evidence.message_id, timestamp=item.updated_at
        )
        extra = (
            [quote]
            if quote and _normalized(quote).casefold() != _normalized(support_text).casefold()
            else ()
        )
        return self._entity_exceeds_anchors(
            "support",
            item.id,
            support_text,
            support_hash,
            anchors,
            extra_texts=extra,
        )

    def visible_sessions(self, sessions: Sequence[SessionRecord]) -> list[SessionRecord]:
        """Filter ``sessions`` against active forgotten-topic terms and semantic anchors."""
        forgotten = self._forgotten_filter()
        if not forgotten.active or not sessions:
            return list(sessions)
        texts = {item.id: _session_text(item) for item in sessions}
        hashes = {entity_id: self._content_hash(text) for entity_id, text in texts.items()}
        if forgotten.has_anchors:
            self._load_indexed_vectors("session", hashes)
        session_max_ids = self._session_max_message_ids()
        return [
            item
            for item in sessions
            if not self._is_session_forgotten(
                item, texts[item.id], hashes[item.id], session_max_ids, forgotten
            )
        ]

    def visible_claims(self, claims: Sequence[MemoryItem]) -> list[MemoryItem]:
        """Filter ``claims`` against active forgotten-topic terms and semantic anchors."""
        forgotten = self._forgotten_filter()
        if not forgotten.active or not claims:
            return list(claims)
        texts = {item.id: " ".join([item.content, *item.aliases]) for item in claims}
        hashes = {entity_id: self._content_hash(text) for entity_id, text in texts.items()}
        if forgotten.has_anchors:
            self._load_indexed_vectors("claim", hashes)
        return [
            item
            for item in claims
            if not self._is_claim_forgotten(item, texts[item.id], hashes[item.id], forgotten)
        ]

    def visible_interventions(
        self, interventions: Sequence[InterventionRecord]
    ) -> list[InterventionRecord]:
        """Filter ``interventions`` against active forgotten-topic terms and semantic anchors."""
        forgotten = self._forgotten_filter()
        if not forgotten.active or not interventions:
            return list(interventions)
        texts = {item.id: _intervention_text(item) for item in interventions}
        hashes = {entity_id: self._content_hash(text) for entity_id, text in texts.items()}
        if forgotten.has_anchors:
            self._load_indexed_vectors("intervention", hashes)
        return [
            item
            for item in interventions
            if not self._is_intervention_forgotten(item, texts[item.id], hashes[item.id], forgotten)
        ]

    def _exceeds_forgotten_anchors(self, text: str, anchors: np.ndarray | None) -> bool:
        if anchors is None or self._embedder is None:
            return False
        try:
            vec = _unit(self._embedder.embed_documents_sync([text]).embeddings[0])
        except Exception:
            return False
        if vec is None or vec.size != anchors.shape[1]:
            return False
        return float((anchors @ vec).max()) >= FORGOTTEN_ANCHOR_CEILING

    def _relevant_excerpts(
        self,
        query: str,
        query_vector: np.ndarray | None,
        claim_round_scores: dict[int, float],
        *,
        allow_index_write: bool,
        since_dt: datetime | None = None,
        until_dt: datetime | None = None,
        session_id: str | None = None,
        broad: bool = False,
        limit: int = DEFAULT_EXCERPT_LIMIT,
        query_entities: set[str] | None = None,
        forgotten: _ForgottenFilter | None = None,
        now: datetime | None = None,
    ) -> list[ContextExcerpt]:
        active_filter = forgotten or _ForgottenFilter()
        excluded = self._excluded_round_ids()
        all_active_refs = {item.id: item for item in self._round_refs() if item.id not in excluded}
        self._sync_round_token_index(all_active_refs)

        refs = {
            rid: ref
            for rid, ref in all_active_refs.items()
            if (session_id is None or ref.session_id == session_id)
            and _in_time_range(ref.created_at, since_dt, until_dt)
        }
        if not refs:
            return []

        # A round never changes once written, so its ID and timestamp identify its content
        # without decrypting it; both are plaintext columns already, so the key reveals nothing
        # an HMAC would hide. Newest first: the embedding budget goes to recent rounds.
        expected = {
            str(item.id): f"round:{item.id}:{item.created_at}"
            for item in sorted(refs.values(), key=lambda ref: ref.id, reverse=True)
        }
        scores = self._semantic_scores(
            query_vector,
            "round",
            expected,
            lambda ids: {
                str(item.id): item.text
                for item in self._decrypt_rounds([refs[int(entity_id)] for entity_id in ids])
            },
            allow_index_write=allow_index_write,
            embed_limit=MAX_ROUND_EMBEDDINGS_PER_RETRIEVAL,
        )
        if query_vector is None and active_filter.has_anchors:
            self._load_indexed_vectors("round", expected)

        blocked_by_anchor: set[int] = set()
        checked_by_vector: set[int] = set()
        if active_filter.has_anchors:
            with self._cache_lock:
                round_table = self._vector_tables.get("round")
                round_vectors: dict[int, np.ndarray] = {}
                if round_table is not None:
                    for rid in refs:
                        key = str(rid)
                        if round_table.hashes.get(key) == expected[key]:
                            vec = round_table.vector(key)
                            if vec is not None:
                                round_vectors[rid] = vec
            for rid, vec in round_vectors.items():
                anchors = active_filter.applicable_anchors(
                    message_id=rid, timestamp=refs[rid].created_at
                )
                if anchors is None:
                    checked_by_vector.add(rid)
                    continue
                if vec.size == anchors.shape[1]:
                    checked_by_vector.add(rid)
                    if float((anchors @ vec).max()) >= FORGOTTEN_ANCHOR_CEILING:
                        blocked_by_anchor.add(rid)

        if session_id is not None:
            ordered_refs = [
                ref
                for ref in sorted(refs.values(), key=lambda item: item.id)
                if ref.id not in blocked_by_anchor
            ]
            loaded_rounds = self._cached_rounds(ordered_refs)
            results: list[ContextExcerpt] = []
            for ref in ordered_refs:
                item = loaded_rounds.get(ref.id)
                if item is None:
                    continue
                if active_filter.matches_terms(
                    item.text, message_id=item.id, timestamp=item.created_at
                ):
                    continue
                if active_filter.has_anchors and item.id not in checked_by_vector:
                    round_anchors = active_filter.applicable_anchors(
                        message_id=item.id, timestamp=item.created_at
                    )
                    if self._exceeds_forgotten_anchors(item.text, round_anchors):
                        continue
                results.append(
                    ContextExcerpt(
                        message_id=item.id,
                        quote=item.user,
                        assistant_reply=item.assistant,
                        created_at=item.created_at,
                        semantic_relevance=scores.get(str(item.id)),
                        lexical_relevance=0.0,
                    )
                )
                if len(results) >= max(limit, BROAD_EXCERPT_LIMIT):
                    break
            return results

        allowed_ids = {rid for rid in refs if rid not in blocked_by_anchor}
        if not allowed_ids:
            return []
        query_tokens = _tokens(query)
        entities = query_entities if query_entities is not None else _named_tokens(query)
        with self._cache_lock:
            bm25_scores, matched_terms, dfs, total_docs = self._round_token_index.score(
                query_tokens, allowed_ids=allowed_ids
            )
        bm25_pass = {
            rid
            for rid, bm25 in bm25_scores.items()
            if _bm25_passes(bm25, matched_terms.get(rid, set()), dfs, total_docs, entities)
        }
        semantic_pass = {
            int(entity_id)
            for entity_id, sim in scores.items()
            if int(entity_id) in allowed_ids and sim >= MIN_ROUND_RELEVANCE
        }
        pointer_pass = {rid for rid in claim_round_scores if rid in allowed_ids}
        accepted_ids = bm25_pass | semantic_pass | pointer_pass

        if not accepted_ids and (since_dt is not None or until_dt is not None):
            accepted_ids = set(sorted(allowed_ids, reverse=True)[: max(limit * 4, 32)])
        if not accepted_ids:
            return []

        accepted_list = sorted(accepted_ids)
        rrf_scores = _fuse_rrf(
            accepted_list,
            {rid: scores[str(rid)] for rid in accepted_list if str(rid) in scores},
            bm25_scores,
            bm25_eligible=bm25_pass if query_vector is not None else None,
            timestamps={rid: refs[rid].created_at for rid in accepted_list},
            now=now or _now(),
        )
        combined_scores = {
            rid: max(rrf_scores.get(rid, 0.0), claim_round_scores.get(rid, 0.0))
            for rid in accepted_list
        }
        pool_ids = sorted(
            accepted_list,
            key=lambda rid: (combined_scores[rid], rid),
            reverse=True,
        )[: max(limit * 5, 48)]

        loaded = self._cached_rounds([refs[rid] for rid in pool_ids])
        filtered_pool: list[tuple[float, _Round]] = []
        for rid in pool_ids:
            item = loaded.get(rid)
            if item is None:
                continue
            if active_filter.matches_terms(
                item.text, message_id=item.id, timestamp=item.created_at
            ):
                continue
            if active_filter.has_anchors and item.id not in checked_by_vector:
                round_anchors = active_filter.applicable_anchors(
                    message_id=item.id, timestamp=item.created_at
                )
                if self._exceeds_forgotten_anchors(item.text, round_anchors):
                    continue
            filtered_pool.append((combined_scores[rid], item))

        if not filtered_pool:
            return []

        selected_rounds = self._select_mmr_rounds(
            filtered_pool,
            limit=limit,
            broad=broad,
        )
        return [
            ContextExcerpt(
                message_id=item.id,
                quote=item.user,
                assistant_reply=item.assistant,
                created_at=item.created_at,
                semantic_relevance=scores.get(str(item.id)),
                lexical_relevance=(
                    min(bm25_scores.get(item.id, 0.0) / 5.0, 1.0)
                    if bm25_scores.get(item.id, 0.0) > 0
                    else 0.0
                ),
            )
            for item in selected_rounds
        ]

    def _select_mmr_rounds(
        self,
        pool: list[tuple[float, _Round]],
        *,
        limit: int,
        broad: bool,
    ) -> list[_Round]:
        """Select up to ``limit`` rounds via MMR (lambda=0.75) with a soft per-session cap."""
        if not pool or limit <= 0:
            return []
        max_rel = max((score for score, _ in pool), default=0.0)
        norm_rel = {item.id: (score / max_rel if max_rel > 0 else 1.0) for score, item in pool}
        with self._cache_lock:
            table = self._vector_tables.get("round")
            vectors: dict[int, np.ndarray | None] = {
                item.id: (table.vector(str(item.id)) if table is not None else None)
                for _, item in pool
            }

        def similarity(left: _Round, right: _Round) -> float:
            left_vec = vectors.get(left.id)
            right_vec = vectors.get(right.id)
            if left_vec is not None and right_vec is not None and left_vec.size == right_vec.size:
                return max(0.0, float(left_vec @ right_vec))
            union = left.tokens | right.tokens
            if not union:
                return 0.0
            return len(left.tokens & right.tokens) / len(union)

        remaining = [item for _, item in pool]
        selected: list[_Round] = []
        session_counts: Counter[str] = Counter()

        while remaining and len(selected) < limit:
            if broad:
                unseen = [item for item in remaining if session_counts[item.session_id] == 0]
                under_cap = unseen or [
                    item
                    for item in remaining
                    if session_counts[item.session_id] < MAX_EXCERPTS_PER_SESSION
                ]
            else:
                under_cap = [
                    item
                    for item in remaining
                    if session_counts[item.session_id] < MAX_EXCERPTS_PER_SESSION
                ]
            candidates = under_cap if under_cap else remaining
            if not selected:
                best = candidates[0]
            else:
                best = max(
                    candidates,
                    key=lambda item: (
                        MMR_LAMBDA * norm_rel[item.id]
                        - (1.0 - MMR_LAMBDA) * max(similarity(item, chosen) for chosen in selected),
                        norm_rel[item.id],
                        item.id,
                    ),
                )
            selected.append(best)
            session_counts[best.session_id] += 1
            remaining.remove(best)
        return selected

    def consolidation_rounds(self, session_id: str) -> list[tuple[str, str, str]]:
        """Dated rounds of one session that consolidation may summarize.

        Rounds suppressed by forgetting or correction are left out, so closing a session cannot
        write forgotten or superseded content back into its summary.
        """
        refs = self._consolidation_refs(session_id)
        return [(item.created_at, item.user, item.assistant) for item in self._decrypt_rounds(refs)]

    def consolidation_round_ids(self, session_id: str) -> set[int]:
        """IDs of the rounds ``consolidation_rounds`` returns, for checking them at close."""
        return {item.id for item in self._consolidation_refs(session_id)}

    def _consolidation_refs(self, session_id: str) -> list[_RoundRef]:
        excluded = self._excluded_round_ids()
        return [
            item
            for item in self._round_refs()
            if item.session_id == session_id and item.id not in excluded
        ]

    def consolidation_claims(self, session_id: str) -> list[MemoryItem]:
        """Active claims for consolidation: this session's own first, then the most recent."""
        session_rounds = {item.id for item in self._round_refs() if item.session_id == session_id}
        claims = self.list_claims()
        own = [
            item
            for item in claims
            if any(reference.message_id in session_rounds for reference in item.evidence)
        ]
        others = [item for item in claims if item not in own]
        return [*own, *others][:CONSOLIDATION_CLAIM_LIMIT]

    def apply_retention(
        self,
        policy: RetentionPolicy | None = None,
        *,
        dry_run: bool = False,
        now: datetime | None = None,
    ) -> dict[str, int]:
        # Reads and writes share one transaction, so a record changed by another process in
        # between is not overwritten with the snapshot read here.
        with self.transaction():
            result = self._apply_retention(policy, dry_run=dry_run, now=now)
            if not dry_run and any(result.values()):
                self._schedule_vacuum()
            return result

    def _apply_retention(
        self, policy: RetentionPolicy | None, *, dry_run: bool, now: datetime | None
    ) -> dict[str, int]:
        policy = policy or self.load_app_state().retention_policy
        current = now or _now()
        message_ids: list[int] = []
        summaries: list[SessionRecord] = []
        hypotheses: list[MemoryItem] = []
        wellbeing_ids: list[str] = []
        with self._connect() as database:
            if policy.raw_message_days:
                cutoff = _iso(current - timedelta(days=policy.raw_message_days))
                message_ids = [
                    row[0]
                    for row in database.execute(
                        "SELECT id FROM messages WHERE created_at < ?", (cutoff,)
                    ).fetchall()
                ]
                # Wellbeing checks are raw self-reports, so they share the raw-message limit.
                wellbeing_ids = [
                    row[0]
                    for row in database.execute(
                        "SELECT id FROM wellbeing_checks WHERE created_at < ?", (cutoff,)
                    ).fetchall()
                ]
        if policy.session_summary_days:
            cutoff = current - timedelta(days=policy.session_summary_days)
            summaries = [
                item
                for item in self.list_sessions()
                if item.ended_at and datetime.fromisoformat(item.ended_at) < cutoff
            ]
        if policy.stale_hypothesis_days:
            cutoff = current - timedelta(days=policy.stale_hypothesis_days)
            hypotheses = [
                item
                for item in self.list_claims()
                if item.origin is ClaimOrigin.AGENT_HYPOTHESIS
                and item.fit in {ClaimFit.NOT_REVIEWED, ClaimFit.UNSURE}
                and datetime.fromisoformat(item.last_reviewed_at or item.last_seen_at) < cutoff
            ]
        result = {
            "messages": len(message_ids),
            "wellbeing_checks": len(wellbeing_ids),
            "session_summaries": len(summaries),
            "stale_hypotheses": len(hypotheses),
        }
        if dry_run:
            return result
        # A queued Telegram reply older than a cutoff that removed data may quote
        # it; replies queued since then, such as those a crash left behind, stay.
        removal_cutoffs = [
            current - timedelta(days=days)
            for days, removed in (
                (policy.raw_message_days, [*message_ids, *wellbeing_ids]),
                (policy.session_summary_days, summaries),
                (policy.stale_hypothesis_days, hypotheses),
            )
            if days and removed
        ]
        with self.transaction():
            if removal_cutoffs:
                self._discard_telegram_output(before=max(removal_cutoffs))
            self._delete_message_ids(message_ids)
            with self._connect() as database:
                database.executemany(
                    "DELETE FROM wellbeing_checks WHERE id = ?", [(item,) for item in wellbeing_ids]
                )
            for session in summaries:
                _clear_session_reflection(session)
                self.save_session(session)
                self._delete_semantic_entities("session", [session.id])
            for item in hypotheses:
                item.lifecycle = ClaimLifecycle.ARCHIVED
                self._save_claim(item)
                self._delete_semantic_entities("claim", [item.id])
            self._refresh_formulation_links()
            self._clean_pending_ids()
            if any(result.values()):
                self._bump_cache_generation(clear_queries=True)
        return result

    def delete_session(self, session_id: str) -> bool:
        with self.transaction():
            deleted = self._delete_session(session_id)
            if deleted:
                self._schedule_vacuum()
            return deleted

    def _delete_session(self, session_id: str) -> bool:
        with self._connect() as database:
            rows = database.execute(
                "SELECT id FROM messages WHERE session_id = ?", (session_id,)
            ).fetchall()
            exists = database.execute(
                "SELECT 1 FROM sessions WHERE id = ?", (session_id,)
            ).fetchone()
        if exists is None:
            return False
        self._discard_telegram_output()
        self._delete_message_ids([row[0] for row in rows])
        with self._connect() as database:
            database.execute("DELETE FROM sessions WHERE id = ?", (session_id,))
        self._delete_semantic_entities("session", [session_id])
        self._bump_cache_generation(clear_queries=True)
        self._refresh_formulation_links()
        self._clean_pending_ids()
        return True

    def delete_before(self, before: datetime) -> dict[str, int]:
        if before.tzinfo is None:
            before = before.replace(tzinfo=UTC)
        with self.transaction():
            sessions = [
                item
                for item in self.list_sessions()
                if datetime.fromisoformat(item.ended_at or item.last_activity_at) < before
            ]
            deleted = sum(self._delete_session(item.id) for item in sessions)
            with self._connect() as database:
                checks = database.execute(
                    "DELETE FROM wellbeing_checks WHERE created_at < ?", (_iso(before),)
                ).rowcount
                if checks:
                    self._discard_telegram_output()
            if deleted or checks:
                self._bump_cache_generation(clear_queries=True)
                self._schedule_vacuum()
        return {"sessions": deleted, "wellbeing_checks": checks}

    def export(self) -> dict[str, Any]:
        with self._connect() as database:
            rows = database.execute(
                "SELECT id, session_id, role, created_at, payload FROM messages ORDER BY id"
            ).fetchall()
        messages = []
        for row in rows:
            payload = self._decrypt_json(row[4], aad=_aad("messages", row[0], row[2]))
            message: dict[str, Any] = {
                "id": row[0],
                "session_id": row[1],
                "role": row[2],
                "created_at": row[3],
                "content": payload.get("content", ""),
            }
            if payload.get("turn_metadata"):
                message["turn_metadata"] = payload["turn_metadata"]
            tool_exchanges = []
            for model_message in payload.get("model_messages", []):
                for part in model_message.get("parts", []):
                    part_kind = part.get("part_kind")
                    if part_kind not in {"tool-call", "tool-return", "retry-prompt"}:
                        continue
                    if part_kind == "retry-prompt" and not part.get("tool_name"):
                        continue
                    content = part.get("args") if part_kind == "tool-call" else part.get("content")
                    if part_kind == "tool-call" and isinstance(content, str):
                        with suppress(json.JSONDecodeError):
                            content = json.loads(content)
                    exchange = {
                        "direction": "input" if part_kind == "tool-call" else "output",
                        "tool_name": part.get("tool_name"),
                        "content": content,
                    }
                    if part_kind != "tool-call":
                        exchange["outcome"] = part.get("outcome", "retry")
                    tool_exchanges.append(exchange)
            if tool_exchanges:
                message["tool_exchanges"] = tool_exchanges
            messages.append(message)
        return {
            "schema_version": SCHEMA_VERSION.decode(),
            "app": self.load_app_state().model_dump(mode="json"),
            "case_formulation": self.load_formulation().model_dump(mode="json"),
            "claims": [
                item.model_dump(mode="json") for item in self.list_claims(include_inactive=True)
            ],
            "process_preferences": [
                item.model_dump(mode="json") for item in self.list_process_preferences()
            ],
            "support_choices": [
                item.model_dump(mode="json") for item in self.list_support_choices()
            ],
            "interventions": [item.model_dump(mode="json") for item in self.list_interventions()],
            "sessions": [session.model_dump(mode="json") for session in self.list_sessions()],
            "messages": messages,
            "suppressed_round_ids": sorted(self._suppressed_round_ids()),
            "telegram_outbox": [
                item.model_dump(mode="json") for _id, item in self.list_telegram_output()
            ],
            "wellbeing_checks": [
                {**item.model_dump(mode="json"), "raw_score": item.raw_score}
                for item in self.list_wellbeing_checks()
            ],
        }

    def record_wellbeing_check(
        self, answers: list[int], now: datetime | None = None
    ) -> WellbeingCheck:
        check = WellbeingCheck(id=f"wb_{uuid4().hex[:10]}", created_at=_iso(now), answers=answers)
        with self._connect() as database:
            database.execute(
                "INSERT INTO wellbeing_checks(id, created_at, payload) VALUES (?, ?, ?)",
                (
                    check.id,
                    check.created_at,
                    self._encrypt_model(check, aad=_aad("wellbeing_checks", check.id)),
                ),
            )
        return check

    def list_wellbeing_checks(self) -> list[WellbeingCheck]:
        with self._connect() as database:
            rows = database.execute(
                "SELECT id, payload FROM wellbeing_checks ORDER BY created_at, id"
            ).fetchall()
        return [
            WellbeingCheck.model_validate(
                self._decrypt_json(payload, aad=_aad("wellbeing_checks", check_id))
            )
            for check_id, payload in rows
        ]

    def forget_wellbeing_check(self, check_id: str) -> bool:
        with self.transaction(), self._connect() as database:
            deleted = database.execute(
                "DELETE FROM wellbeing_checks WHERE id = ?", (check_id,)
            ).rowcount
            if deleted:
                # A queued Telegram view may show this score.
                self._discard_telegram_output()
                self._schedule_vacuum()
        return bool(deleted)

    def load_secret(self, name: str) -> bytes | None:
        return self._read_state(f"secret:{name}")

    def save_secret(self, name: str, payload: bytes) -> None:
        self._write_state(f"secret:{name}", payload)

    def delete_secret(self, name: str) -> None:
        with self.transaction(), self._connect() as database:
            deleted = database.execute(
                "DELETE FROM state WHERE name = ?", (f"secret:{name}",)
            ).rowcount
            if deleted:
                self._schedule_vacuum()

    def delete_all(self) -> None:
        with self.transaction(), self._connect() as database:
            # The discard counter lives in the state table, which is wiped here;
            # it must still move forward so a view rendered before the wipe is
            # not queued after it.
            epoch = self.telegram_output_epoch() + 1
            for table in (
                "semantic_index",
                "messages",
                "sessions",
                "memory_items",
                "interventions",
                "process_preferences",
                "support_choices",
                "telegram_outbox",
                "wellbeing_checks",
                "state",
            ):
                database.execute(f"DELETE FROM {table}")
            self._write_state("schema_version", SCHEMA_VERSION)
            self._write_state("telegram_output_epoch", str(epoch).encode())
            self._schedule_vacuum()
        self._clear_caches()

    def _save_claim(self, item: MemoryItem) -> None:
        with self._connect() as database:
            database.execute(
                "INSERT INTO memory_items(id, kind, origin, fit, lifecycle, first_seen_at, "
                "last_seen_at, payload) VALUES (?, ?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(id) DO UPDATE SET kind = excluded.kind, origin = excluded.origin, "
                "fit = excluded.fit, lifecycle = excluded.lifecycle, "
                "last_seen_at = excluded.last_seen_at, payload = excluded.payload",
                (
                    item.id,
                    item.kind.value,
                    item.origin.value,
                    item.fit.value,
                    item.lifecycle.value,
                    item.first_seen_at,
                    item.last_seen_at,
                    self._encrypt_model(item, aad=_aad("memory_items", item.id)),
                ),
            )

    def _save_intervention(self, item: InterventionRecord) -> None:
        with self._connect() as database:
            database.execute(
                "INSERT INTO interventions(id, state, updated_at, payload) VALUES (?, ?, ?, ?) "
                "ON CONFLICT(id) DO UPDATE SET state = excluded.state, "
                "updated_at = excluded.updated_at, payload = excluded.payload",
                (
                    item.id,
                    item.state.value,
                    item.updated_at,
                    self._encrypt_model(item, aad=_aad("interventions", item.id)),
                ),
            )

    def _save_process_preference(self, item: ProcessPreference) -> None:
        with self._connect() as database:
            database.execute(
                "INSERT INTO process_preferences(id, updated_at, payload) VALUES (?, ?, ?) "
                "ON CONFLICT(id) DO UPDATE SET updated_at = excluded.updated_at, "
                "payload = excluded.payload",
                (
                    item.id,
                    item.updated_at,
                    self._encrypt_model(item, aad=_aad("process_preferences", item.id)),
                ),
            )

    def _save_support_choice(self, item: SupportChoice) -> None:
        with self._connect() as database:
            database.execute(
                "INSERT INTO support_choices(id, updated_at, payload) VALUES (?, ?, ?) "
                "ON CONFLICT(id) DO UPDATE SET updated_at = excluded.updated_at, "
                "payload = excluded.payload",
                (
                    item.id,
                    item.updated_at,
                    self._encrypt_model(item, aad=_aad("support_choices", item.id)),
                ),
            )

    def _get_claim(self, item_id: str) -> MemoryItem:
        with self._connect() as database:
            row = database.execute(
                "SELECT payload FROM memory_items WHERE id = ?", (item_id,)
            ).fetchone()
        if row is None:
            raise KeyError(f"Unknown claim: {item_id}")
        return self._decrypt_model(row[0], MemoryItem, aad=_aad("memory_items", item_id))

    def _get_intervention(self, record_id: str) -> InterventionRecord:
        with self._connect() as database:
            row = database.execute(
                "SELECT payload FROM interventions WHERE id = ?", (record_id,)
            ).fetchone()
        if row is None:
            raise KeyError(f"Unknown intervention: {record_id}")
        return self._decrypt_model(row[0], InterventionRecord, aad=_aad("interventions", record_id))

    def _round_refs(self) -> list[_RoundRef]:
        """Every archived round in ID order, from plaintext columns only."""
        with self._connect() as database:
            rows = database.execute(
                "SELECT id, session_id, role, created_at FROM messages ORDER BY id"
            ).fetchall()
        refs = []
        for index, (message_id, session_id, role, created_at) in enumerate(rows):
            if role != "user":
                continue
            following = rows[index + 1] if index + 1 < len(rows) else None
            reply_id = (
                following[0]
                if following and following[2] == "assistant" and following[1] == session_id
                else None
            )
            refs.append(_RoundRef(message_id, session_id, created_at, reply_id))
        return refs

    def _decrypt_rounds(self, refs: list[_RoundRef]) -> Iterator[_Round]:
        """Decrypt rounds in batches, without caching them."""
        for start in range(0, len(refs), 500):
            batch = refs[start : start + 500]
            wanted = [
                message_id
                for ref in batch
                for message_id in (ref.id, ref.reply_id)
                if message_id is not None
            ]
            with self._connect() as database:
                payloads = dict(
                    database.execute(
                        "SELECT id, payload FROM messages WHERE id IN "
                        f"({','.join('?' for _ in wanted)})",
                        wanted,
                    ).fetchall()
                )
            for ref in batch:
                if ref.id not in payloads:
                    continue
                user = self._decrypt_json(
                    payloads[ref.id], aad=_aad("messages", ref.id, "user")
                ).get("content", "")
                assistant = (
                    self._decrypt_json(
                        payloads[ref.reply_id], aad=_aad("messages", ref.reply_id, "assistant")
                    ).get("content", "")
                    if ref.reply_id is not None and ref.reply_id in payloads
                    else ""
                )
                yield _Round(
                    id=ref.id,
                    session_id=ref.session_id,
                    created_at=ref.created_at,
                    user=user,
                    assistant=assistant,
                    tokens=frozenset(_tokens(f"{user}\n{assistant}")),
                )

    def _cached_rounds(self, refs: list[_RoundRef]) -> dict[int, _Round]:
        """Decrypt a bounded set of rounds through a small LRU of recently used ones.

        A cached round is reused only if its timestamp still matches: an ID can come back with
        other content after a rolled-back transaction.
        """
        found: dict[int, _Round] = {}
        missing: list[_RoundRef] = []
        with self._cache_lock:
            generation = self._cache_generation
            for ref in refs:
                cached = self._round_cache.get(ref.id)
                if cached is not None and cached.created_at == ref.created_at:
                    self._round_cache.move_to_end(ref.id)
                    found[ref.id] = cached
                else:
                    missing.append(ref)
        loaded = {item.id: item for item in self._decrypt_rounds(missing)}
        found.update(loaded)
        with self._cache_lock:
            if self._cache_generation == generation:
                self._round_cache.update(loaded)
                while len(self._round_cache) > ROUND_TEXT_CACHE_SIZE:
                    self._round_cache.popitem(last=False)
        return found

    def _clear_caches(self) -> None:
        with self._cache_lock:
            self._cache_generation += 1
            self._vector_tables.clear()
            self._round_cache.clear()
            self._round_token_index.clear()
            self._query_vector_cache.clear()

    def _bump_cache_generation(self, *, clear_queries: bool = False) -> None:
        with self._cache_lock:
            self._cache_generation += 1
            if clear_queries:
                self._query_vector_cache.clear()

    def _prune_round_caches(self, round_ids: Iterable[int], *, clear_queries: bool = True) -> None:
        ids = set(round_ids)
        with self._cache_lock:
            self._cache_generation += 1
            for round_id in ids:
                self._round_cache.pop(round_id, None)
                self._round_token_index.remove(round_id)
            round_table = self._vector_tables.get("round")
            if round_table is not None:
                for round_id in ids:
                    round_table.remove(str(round_id))
            if clear_queries:
                self._query_vector_cache.clear()

    def _prune_vector_cache(self, entity_type: str, entity_ids: Iterable[str]) -> None:
        ids = list(entity_ids)
        with self._cache_lock:
            self._cache_generation += 1
            table = self._vector_tables.get(entity_type)
            if table is not None:
                for entity_id in ids:
                    table.remove(entity_id)
            if entity_type == "round":
                for entity_id in ids:
                    with suppress(ValueError):
                        round_id = int(entity_id)
                        self._round_cache.pop(round_id, None)
                        self._round_token_index.remove(round_id)

    def _message_time(self, message_id: int) -> str | None:
        with self._connect() as database:
            row = database.execute(
                "SELECT created_at FROM messages WHERE id = ?", (message_id,)
            ).fetchone()
        return None if row is None else row[0]

    def _excluded_round_ids(self) -> set[int]:
        """Rounds no retrieval or consolidation may return: forgotten or superseded provenance.

        A forgotten claim takes every evidence round with it. A corrected one takes only the
        rounds that supported its old wording: the correcting round holds the current account.
        """
        return self._suppressed_round_ids() | {
            reference.message_id
            for item in self.list_claims(include_inactive=True)
            if item.lifecycle is ClaimLifecycle.ARCHIVED or item.superseded_content
            for reference in item.evidence
            if item.lifecycle is ClaimLifecycle.ARCHIVED
            or reference.relation is EvidenceRelation.SUPPORTS
        }

    def _suppressed_round_ids(self) -> set[int]:
        payload = self._read_state("suppressed_rounds")
        return set() if payload is None else set(json.loads(payload))

    def _suppress_rounds(self, round_ids: set[int]) -> None:
        if not round_ids:
            return
        suppressed = self._suppressed_round_ids() | round_ids
        self._write_state("suppressed_rounds", json.dumps(sorted(suppressed)).encode())
        self._delete_semantic_entities("round", [str(item) for item in round_ids])
        self._prune_round_caches(round_ids, clear_queries=True)

    def _rounds_carrying(
        self,
        wordings: Iterable[str],
        *,
        exclude_round_ids: set[int] | frozenset[int] = frozenset(),
    ) -> set[int]:
        """Rounds whose user message or assistant reply repeats any of these wordings.

        A wording shorter than three words is too generic to match by content ("tired" occurs in
        "retired"); its own evidence rounds are still suppressed by provenance.
        """
        wordings = [
            wording
            for wording in wordings
            if wording and len(re.findall(r"\w+", wording)) >= MIN_FORGET_QUOTE_WORDS
        ]
        if not wordings:
            return set()
        refs = [ref for ref in self._round_refs() if ref.id not in exclude_round_ids]
        return {
            item.id
            for item in self._decrypt_rounds(refs)
            if any(
                _carries(wording, item.user) or _carries(wording, item.assistant)
                for wording in wordings
            )
        }

    def _query_vector(self, query: str) -> np.ndarray | None:
        if not self._embedder or not self._embedding_model or not query.strip():
            return None
        cache_key = (self._embedding_model, _normalized(query).casefold())
        with self._cache_lock:
            generation = self._cache_generation
            if cache_key in self._query_vector_cache:
                self._query_vector_cache.move_to_end(cache_key)
                return self._query_vector_cache[cache_key]
        try:
            vector = _unit(self._embedder.embed_query_sync(query).embeddings[0])
        except Exception as error:
            raise MemoryError(
                "Semantic memory is unavailable. Run `filo setup` and try again."
            ) from error
        with self._cache_lock:
            if self._cache_generation == generation:
                self._query_vector_cache[cache_key] = vector
                self._query_vector_cache.move_to_end(cache_key)
                while len(self._query_vector_cache) > QUERY_VECTOR_CACHE_SIZE:
                    self._query_vector_cache.popitem(last=False)
        return vector

    def _load_indexed_vectors(self, entity_type: str, expected: dict[str, str]) -> None:
        """Load existing SQLite vectors for ``expected`` into RAM without a query vector."""
        if not self._embedding_model or not expected:
            return
        with self._cache_lock:
            generation = self._cache_generation
            table = self._vector_tables.setdefault(entity_type, _VectorTable())
            for entity_id, content_hash in expected.items():
                if entity_id in table.hashes and table.hashes[entity_id] != content_hash:
                    table.remove(entity_id)
            missing = [item for item in expected if item not in table.rows]
            capacity = len(table.ids) + len(missing)
        if not missing:
            return
        for start in range(0, len(missing), 500):
            batch = missing[start : start + 500]
            with self._connect() as database:
                rows = database.execute(
                    "SELECT entity_id, content_hash, dimensions, payload FROM semantic_index "
                    "WHERE model = ? AND entity_type = ? AND entity_id IN "
                    f"({','.join('?' for _ in batch)})",
                    (self._embedding_model, entity_type, *batch),
                ).fetchall()
            batch_loaded: dict[str, np.ndarray] = {}
            for entity_id, content_hash, dimensions, payload in rows:
                if expected[entity_id] != content_hash:
                    continue
                raw = self._decrypt(payload, aad=_aad("semantic_index", entity_type, entity_id))
                unit: np.ndarray | None = None
                if len(raw) == dimensions * 2:
                    unit = _unit(np.frombuffer(raw, dtype="<f2").astype(np.float32))
                elif len(raw) == dimensions * 4:
                    unit = _unit(np.frombuffer(raw, dtype="<f4"))
                if unit is not None:
                    batch_loaded[entity_id] = unit
            self._put_vectors(table, expected, batch_loaded, capacity, generation=generation)

    def _semantic_text_scores(
        self,
        query_vector: np.ndarray | None,
        entity_type: str,
        texts: dict[str, str],
        *,
        allow_index_write: bool,
    ) -> dict[str, float]:
        return self._semantic_scores(
            query_vector,
            entity_type,
            {entity_id: self._content_hash(text) for entity_id, text in texts.items()},
            lambda ids: {entity_id: texts[entity_id] for entity_id in ids},
            allow_index_write=allow_index_write,
        )

    def _semantic_scores(
        self,
        query_vector: np.ndarray | None,
        entity_type: str,
        expected: dict[str, str],
        texts_for: Callable[[list[str]], dict[str, str]],
        *,
        allow_index_write: bool,
        embed_limit: int | None = None,
    ) -> dict[str, float]:
        """Score every expected entity, loading or embedding only what the table lacks.

        ``expected`` maps entity IDs to content hashes, in the order to embed missing ones.
        Rows the table holds for anything not expected, or under another hash, are dropped, so
        deletion, suppression and correction reach the in-process table without a callback.
        """
        embedder = self._embedder
        if query_vector is None or embedder is None:
            return {}
        try:
            with self._cache_lock:
                generation = self._cache_generation
                table = self._vector_tables.setdefault(entity_type, _VectorTable())
                for entity_id in [
                    item for item in table.ids if expected.get(item) != table.hashes[item]
                ]:
                    table.remove(entity_id)
                missing = [item for item in expected if item not in table.rows]
                capacity = len(table.ids) + len(missing)
            found: set[str] = set()
            loaded: dict[str, np.ndarray] = {}
            for start in range(0, len(missing), 500):
                batch = missing[start : start + 500]
                with self._connect() as database:
                    rows = database.execute(
                        "SELECT entity_id, content_hash, dimensions, payload FROM semantic_index "
                        "WHERE model = ? AND entity_type = ? AND entity_id IN "
                        f"({','.join('?' for _ in batch)})",
                        (self._embedding_model, entity_type, *batch),
                    ).fetchall()
                batch_loaded: dict[str, np.ndarray] = {}
                for entity_id, content_hash, dimensions, payload in rows:
                    if expected[entity_id] != content_hash:
                        continue
                    raw = self._decrypt(payload, aad=_aad("semantic_index", entity_type, entity_id))
                    # Packed little-endian float16 (filo-2) or legacy float32; any other layout
                    # is rebuilt below.
                    unit: np.ndarray | None = None
                    if len(raw) == dimensions * 2:
                        unit = _unit(np.frombuffer(raw, dtype="<f2").astype(np.float32))
                    elif len(raw) == dimensions * 4:
                        unit = _unit(np.frombuffer(raw, dtype="<f4"))
                    if unit is not None:
                        batch_loaded[entity_id] = unit
                # Straight into the matrix, so a cold start never holds the vectors twice.
                self._put_vectors(table, expected, batch_loaded, capacity, generation=generation)
                found.update(batch_loaded)
            embed = [item for item in missing if item not in found][:embed_limit]
            if embed:
                texts = texts_for(embed)
                embed = [item for item in embed if item in texts]
                result = embedder.embed_documents_sync([texts[item] for item in embed])
                rows_to_write = []
                for entity_id, vector in zip(embed, result.embeddings, strict=True):
                    unit = _unit(vector)
                    if unit is None:
                        continue
                    packed = unit.astype("<f2")
                    loaded[entity_id] = unit
                    rows_to_write.append(
                        (
                            entity_type,
                            entity_id,
                            self._embedding_model,
                            expected[entity_id],
                            packed.size,
                            self._encrypt(
                                packed.tobytes(),
                                aad=_aad("semantic_index", entity_type, entity_id),
                            ),
                        )
                    )
                if allow_index_write and rows_to_write:
                    with self._connect() as database:
                        database.executemany(
                            "INSERT INTO semantic_index(entity_type, entity_id, model, "
                            "content_hash, dimensions, payload) VALUES (?, ?, ?, ?, ?, ?) "
                            "ON CONFLICT(entity_type, entity_id) DO UPDATE SET "
                            "model = excluded.model, content_hash = excluded.content_hash, "
                            "dimensions = excluded.dimensions, payload = excluded.payload",
                            rows_to_write,
                        )
            self._put_vectors(table, expected, loaded, capacity, generation=generation)
            with self._cache_lock:
                return {
                    entity_id: score
                    for entity_id, score in table.scores(query_vector).items()
                    if entity_id in expected
                }
        except MemoryError:
            raise
        except Exception as error:
            raise MemoryError(
                "Semantic memory is unavailable. Run `filo setup` and try again."
            ) from error

    def _put_vectors(
        self,
        table: _VectorTable,
        expected: dict[str, str],
        vectors: dict[str, np.ndarray],
        capacity: int,
        *,
        generation: int | None = None,
    ) -> None:
        if not vectors:
            return
        with self._cache_lock:
            if generation is not None and self._cache_generation != generation:
                return
            table.reserve(
                max(capacity, len(table.ids) + len(vectors)), next(iter(vectors.values())).size
            )
            for entity_id, unit in vectors.items():
                table.put(entity_id, expected[entity_id], unit)

    def _delete_semantic_entities(self, entity_type: str, entity_ids: list[str]) -> None:
        if not entity_ids:
            return
        with self._connect() as database:
            database.executemany(
                "DELETE FROM semantic_index WHERE entity_type = ? AND entity_id = ?",
                ((entity_type, entity_id) for entity_id in entity_ids),
            )
        self._prune_vector_cache(entity_type, entity_ids)

    def _delete_message_ids(self, message_ids: list[int]) -> None:
        if not message_ids:
            return
        message_set = set(message_ids)
        with self._connect() as database:
            session_ids = {
                row[0]
                for row in database.execute(
                    f"SELECT DISTINCT session_id FROM messages WHERE id IN "
                    f"({','.join('?' for _ in message_ids)})",
                    message_ids,
                ).fetchall()
            }
            database.executemany(
                "DELETE FROM messages WHERE id = ?", ((item,) for item in message_ids)
            )
        self._delete_semantic_entities("round", [str(item) for item in message_ids])
        self._prune_round_caches(message_ids, clear_queries=True)
        for claim in self.list_claims(include_inactive=True):
            claim.evidence = [
                reference for reference in claim.evidence if reference.message_id not in message_set
            ]
            if claim.evidence:
                self._save_claim(claim)
            else:
                with self._connect() as database:
                    database.execute("DELETE FROM memory_items WHERE id = ?", (claim.id,))
                self._delete_semantic_entities("claim", [claim.id])
        for record in self.list_interventions():
            record.evidence_message_ids = [
                item for item in record.evidence_message_ids if item not in message_set
            ]
            if record.consent_evidence and record.consent_evidence.message_id in message_set:
                record.consent_evidence = None
            if not record.evidence_message_ids:
                self._delete_semantic_entities("intervention", [record.id])
                record.description = "Content removed by retention or selective deletion."
                record.prediction = None
                record.planned_for = None
                record.if_then_plan = None
                record.context = None
                record.outcome = None
                record.user_appraisal = None
                record.unwanted_effects = None
                record.follow_up_information = None
                record.state = InterventionState.STOPPED
            self._save_intervention(record)
        self._delete_preferences(
            [
                item.id
                for item in self.list_process_preferences()
                if item.evidence.message_id in message_set
            ]
        )
        self._delete_support_choices(
            [
                item.id
                for item in self.list_support_choices()
                if item.evidence.message_id in message_set
            ]
        )
        for session in self.list_sessions():
            if session.id in session_ids:
                _clear_session_reflection(session)
                self.save_session(session)
                self._delete_semantic_entities("session", [session.id])

    def _content_hash(self, content: str) -> str:
        return hmac.new(self._hash_key, content.encode(), hashlib.sha256).hexdigest()

    def _refresh_formulation_links(self) -> None:
        formulation = self.load_formulation()
        if not formulation.evidence:
            return
        self.save_formulation_links(
            formulation.evidence,
            proposed_focus=formulation.proposed_focus,
        )

    def _rebuild_claim_conflicts(self) -> None:
        claims = self.list_claims()
        for claim in claims:
            claim.conflict_ids = []
        for index, left in enumerate(claims):
            for right in claims[index + 1 :]:
                if left.kind is right.kind and _claims_conflict(left.content, right.content):
                    left.conflict_ids.append(right.id)
                    right.conflict_ids.append(left.id)
        for claim in claims:
            self._save_claim(claim)

    def _invalidate_derived_text(
        self, old: str, new: str, *, forgotten_id: str | None = None
    ) -> None:
        formulation = self.load_formulation()
        for field_name in ("accepted_focus", "proposed_focus"):
            value = getattr(formulation, field_name)
            if value:
                setattr(formulation, field_name, _replace_derived(value, old, new) or None)
        self._save_formulation(formulation)
        stopped: set[str] = set()
        # A rewritten record's vector still encodes the removed wording until it is rebuilt.
        rewritten: dict[str, list[str]] = {"intervention": [], "session": []}
        for intervention in self.list_interventions():
            before = intervention.model_dump()
            if forgotten_id:
                intervention.linked_claim_ids = [
                    item for item in intervention.linked_claim_ids if item != forgotten_id
                ]
            for field_name in (
                "description",
                "prediction",
                "planned_for",
                "if_then_plan",
                "context",
                "outcome",
                "user_appraisal",
                "unwanted_effects",
                "follow_up_information",
            ):
                value = getattr(intervention, field_name)
                if value:
                    setattr(intervention, field_name, _replace_derived(value, old, new) or None)
            if not intervention.description:
                intervention.description = "Content removed by user request."
                intervention.state = InterventionState.STOPPED
                stopped.add(intervention.id)
            if intervention.model_dump() != before:
                rewritten["intervention"].append(intervention.id)
            self._save_intervention(intervention)
        for session in self.list_sessions():
            before = session.model_dump()
            session.summary = _replace_derived(session.summary, old, new)
            for field_name in SESSION_REFLECTION_LIST_FIELDS:
                setattr(
                    session,
                    field_name,
                    [
                        updated
                        for value in getattr(session, field_name)
                        if (updated := _replace_derived(value, old, new))
                    ],
                )
            if session.model_dump() != before:
                rewritten["session"].append(session.id)
            self.save_session(session)
        for entity_type, ids in rewritten.items():
            self._delete_semantic_entities(entity_type, ids)
        if stopped:
            app = self.load_app_state()
            if app.pending_intervention_id in stopped:
                app.pending_intervention_id = None
                self.save_app_state(app)

    def _clear_pending_hypothesis(self, item_id: str) -> None:
        app = self.load_app_state()
        if app.pending_hypothesis_id == item_id:
            app.pending_hypothesis_id = None
            self.save_app_state(app)

    def queue_telegram_output(
        self,
        deliveries: list[TelegramDelivery],
        *,
        update_offset: int | None = None,
        consent_version: str | None = None,
        rendered_at_epoch: int | None = None,
        now: datetime | None = None,
    ) -> bool:
        """Queue replies and record the update that produced them in one transaction.

        With ``rendered_at_epoch``, nothing is written and False is returned if a
        deletion discarded queued output after the replies were rendered, since
        they may quote what it removed.
        """
        with self.transaction():
            if rendered_at_epoch is not None and rendered_at_epoch != self.telegram_output_epoch():
                return False
            with self._connect() as database:
                timestamp = _iso(now)
                for item in deliveries:
                    cursor = database.execute(
                        "INSERT INTO telegram_outbox(created_at, payload) VALUES (?, ?)",
                        (timestamp, b""),
                    )
                    if cursor.lastrowid is None:
                        raise RuntimeError(
                            "SQLite did not return an ID for the queued Telegram reply."
                        )
                    entry_id = cursor.lastrowid
                    database.execute(
                        "UPDATE telegram_outbox SET payload = ? WHERE id = ?",
                        (
                            self._encrypt_model(item, aad=_aad("telegram_outbox", entry_id)),
                            entry_id,
                        ),
                    )
            if update_offset is None and consent_version is None:
                return True
            app = self.load_app_state()
            if update_offset is not None:
                app.telegram_update_offset = max(app.telegram_update_offset or 0, update_offset)
            if consent_version is not None:
                app.telegram_consent_version = consent_version
            self.save_app_state(app)
        return True

    def telegram_output_epoch(self) -> int:
        """Count of deletions that discarded queued Telegram output."""
        payload = self._read_state("telegram_output_epoch")
        return 0 if payload is None else int(payload)

    def list_telegram_output(
        self, limit: int | None = None, *, after_id: int = 0
    ) -> list[tuple[int, TelegramDelivery]]:
        with self._connect() as database:
            rows = database.execute(
                "SELECT id, payload FROM telegram_outbox WHERE id > ? ORDER BY id LIMIT ?",
                (after_id, -1 if limit is None else limit),
            ).fetchall()
        return [
            (
                row[0],
                TelegramDelivery.model_validate_json(
                    self._decrypt(row[1], aad=_aad("telegram_outbox", row[0]))
                ),
            )
            for row in rows
        ]

    def remove_telegram_output(self, entry_id: int) -> None:
        with self._connect() as database:
            database.execute("DELETE FROM telegram_outbox WHERE id = ?", (entry_id,))

    def _discard_telegram_output(
        self, before: datetime | None = None, *, count: bool = True
    ) -> None:
        # An undelivered Telegram reply can quote what is being deleted, and
        # nothing ties a queued message to the records it mentions, so a
        # deletion drops every queued reply that could predate it.
        if count:
            self._write_state(
                "telegram_output_epoch", str(self.telegram_output_epoch() + 1).encode()
            )
        with self._connect() as database:
            if before is None:
                database.execute("DELETE FROM telegram_outbox")
            else:
                database.execute(
                    "DELETE FROM telegram_outbox WHERE created_at < ?", (_iso(before),)
                )

    def _clean_pending_ids(self) -> None:
        app = self.load_app_state()
        claim_ids = {item.id for item in self.list_claims()}
        intervention_ids = {item.id for item in self.list_interventions(active_only=True)}
        changed = False
        if app.pending_hypothesis_id not in claim_ids:
            app.pending_hypothesis_id = None
            changed = True
        if app.pending_intervention_id not in intervention_ids:
            app.pending_intervention_id = None
            changed = True
        if changed:
            self.save_app_state(app)

    def _load_or_create_key(self) -> bytes:
        path = self.directory / "memory.key"
        for _ in range(20):
            try:
                key = path.read_bytes()
                if key:
                    restrict_owner_only(path)
                    return key
                # A racing process on a non-hardlink fallback may be mid-write; wait briefly.
                time.sleep(0.01)
                continue
            except FileNotFoundError:
                pass
            key = Fernet.generate_key()
            tmp_path: Path | None = None
            try:
                with tempfile.NamedTemporaryFile(
                    mode="wb",
                    dir=self.directory,
                    prefix=".memory.key.",
                    suffix=".tmp",
                    delete=False,
                ) as handle:
                    tmp_path = Path(handle.name)
                    restrict_owner_only(tmp_path)
                    handle.write(key)
                    handle.flush()
                    os.fsync(handle.fileno())
                restrict_owner_only(tmp_path)
                try:
                    os.link(tmp_path, path)
                except FileExistsError:
                    continue
                except OSError:
                    try:
                        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
                    except FileExistsError:
                        continue
                    with os.fdopen(descriptor, "wb") as key_file:
                        key_file.write(key)
                        key_file.flush()
                        os.fsync(key_file.fileno())
                restrict_owner_only(path)
                return key
            finally:
                if tmp_path is not None:
                    with suppress(OSError):
                        tmp_path.unlink(missing_ok=True)
        raise MemoryError("Could not initialize the local encryption key.")

    @property
    def _transaction(self) -> sqlite3.Connection | None:
        return getattr(self._local, "transaction", None)

    @_transaction.setter
    def _transaction(self, database: sqlite3.Connection | None) -> None:
        self._local.transaction = database

    def _schedule_vacuum(self) -> None:
        if self._ephemeral:
            return
        if self._transaction is not None:
            self._local.needs_vacuum = True
        else:
            self._vacuum()

    def _vacuum(self) -> None:
        if self._ephemeral or self._transaction is not None:
            return
        database = sqlite3.connect(
            self.database_path, autocommit=True, timeout=BUSY_TIMEOUT_SECONDS
        )
        try:
            database.execute("PRAGMA secure_delete = ON")
            database.execute("PRAGMA temp_store = MEMORY")
            with suppress(sqlite3.OperationalError):
                database.execute("VACUUM")
        finally:
            database.close()
        restrict_owner_only(self.database_path)

    @contextmanager
    def transaction(self) -> Generator[None]:
        with self._ephemeral_lock if self._ephemeral else nullcontext():
            yield from self._transaction_scope()

    def _transaction_scope(self) -> Iterator[None]:
        if self._transaction is not None:
            yield
            return
        if self._ephemeral_database is not None:
            self._transaction = self._ephemeral_database
            try:
                with self._ephemeral_database:
                    yield
            except BaseException:
                # SQLite hands a rolled-back row ID out again, so nothing read inside the
                # transaction may outlive it.
                self._clear_caches()
                raise
            finally:
                self._transaction = None
            return
        # BEGIN IMMEDIATE takes the write lock before the first read. A deferred
        # transaction that reads and then writes cannot wait for a concurrent
        # writer (the Telegram listener and a CLI command share this file):
        # SQLite fails the lock upgrade at once with "database is locked"
        # instead of honoring the busy timeout.
        database = sqlite3.connect(
            self.database_path, autocommit=True, timeout=BUSY_TIMEOUT_SECONDS
        )
        self._transaction = database
        self._local.needs_vacuum = False
        needs_vacuum = False
        try:
            database.execute("PRAGMA foreign_keys = ON")
            database.execute("PRAGMA secure_delete = ON")
            database.execute("BEGIN IMMEDIATE")
            try:
                _require_current_generation(database)
                yield
            except BaseException:
                if database.in_transaction:
                    database.execute("ROLLBACK")
                self._local.needs_vacuum = False
                self._clear_caches()
                raise
            database.execute("COMMIT")
            needs_vacuum = bool(getattr(self._local, "needs_vacuum", False))
            self._local.needs_vacuum = False
        finally:
            self._transaction = None
            database.close()
        if needs_vacuum:
            self._vacuum()

    @contextmanager
    def _connect(self) -> Generator[sqlite3.Connection]:
        with self._ephemeral_lock if self._ephemeral else nullcontext():
            yield from self._connection_scope()

    def _connection_scope(self) -> Iterator[sqlite3.Connection]:
        if self._transaction is not None:
            yield self._transaction
            return
        database = self._ephemeral_database or self._open_connection()
        try:
            with database:
                yield database
        finally:
            if not self._ephemeral:
                database.close()

    def _open_connection(self) -> sqlite3.Connection:
        database = sqlite3.connect(
            self.database_path, autocommit=True, timeout=BUSY_TIMEOUT_SECONDS
        )
        # The pragma is a no-op inside a transaction, so it is set before leaving autocommit.
        database.execute("PRAGMA foreign_keys = ON")
        database.execute("PRAGMA secure_delete = ON")
        # Checked before the deferred transaction starts, so an upgrade could in principle land
        # between this check and the first statement. Accepted: an upgrade from another release
        # while one connection opens is not a supported path, and transactions recheck it.
        try:
            _require_current_generation(database)
        except BaseException:
            database.close()
            raise
        database.autocommit = False
        return database

    def _read_state(self, name: str) -> bytes | None:
        with self._connect() as database:
            row = database.execute("SELECT payload FROM state WHERE name = ?", (name,)).fetchone()
        return None if row is None else self._decrypt(row[0], aad=_aad("state", name))

    def _write_state(self, name: str, payload: bytes) -> None:
        with self._connect() as database:
            database.execute(
                "INSERT INTO state(name, payload) VALUES (?, ?) "
                "ON CONFLICT(name) DO UPDATE SET payload = excluded.payload, "
                "updated_at = CURRENT_TIMESTAMP",
                (name, self._encrypt(payload, aad=_aad("state", name))),
            )

    def _encrypt(self, plaintext: bytes, *, aad: bytes) -> bytes:
        nonce = os.urandom(AEAD_NONCE_BYTES)
        return AEAD_VERSION + nonce + self._aead.encrypt(nonce, plaintext, aad)

    def _decrypt(self, payload: bytes, *, aad: bytes) -> bytes:
        if len(payload) < 1 + AEAD_NONCE_BYTES + AEAD_TAG_BYTES or payload[:1] != AEAD_VERSION:
            raise MemoryError("The local key cannot decrypt this memory database.")
        nonce = payload[1 : 1 + AEAD_NONCE_BYTES]
        ciphertext = payload[1 + AEAD_NONCE_BYTES :]
        try:
            return self._aead.decrypt(nonce, ciphertext, aad)
        except InvalidTag as error:
            raise MemoryError("The local key cannot decrypt this memory database.") from error

    def _decrypt_v1(self, payload: bytes) -> bytes:
        try:
            return self._legacy_fernet.decrypt(payload)
        except InvalidToken as error:
            raise MemoryError("The local key cannot decrypt this memory database.") from error

    def _encrypt_json(self, value: Any, *, aad: bytes) -> bytes:
        return self._encrypt(json.dumps(value, ensure_ascii=False).encode(), aad=aad)

    def _decrypt_json(self, payload: bytes, *, aad: bytes) -> dict[str, Any]:
        return json.loads(self._decrypt(payload, aad=aad))

    def _encrypt_model(self, value: BaseModel, *, aad: bytes) -> bytes:
        return self._encrypt(value.model_dump_json().encode(), aad=aad)

    def _decrypt_model[ModelT: BaseModel](
        self, payload: bytes, model: type[ModelT], *, aad: bytes
    ) -> ModelT:
        return model.model_validate_json(self._decrypt(payload, aad=aad))


def _claim_allowed_in_formulation(item: MemoryItem, field_name: str) -> bool:
    if item.lifecycle is not ClaimLifecycle.ACTIVE or _is_stale_hypothesis(item):
        return False
    if item.origin is ClaimOrigin.USER_STATEMENT:
        return field_name not in {"open_hypotheses", "shared_hypotheses"}
    if item.fit is ClaimFit.DOES_NOT_FIT:
        return False
    if field_name == "open_hypotheses":
        return item.fit in {ClaimFit.NOT_REVIEWED, ClaimFit.UNSURE, ClaimFit.PARTLY_FITS}
    if field_name == "shared_hypotheses":
        return item.fit in {ClaimFit.FITS, ClaimFit.PARTLY_FITS}
    return False


def _formulation_text(item: MemoryItem) -> str:
    # A claim about another person stays in the formulation, attributed to the user who told it.
    return f"User's account: {item.content}" if item.about_others else item.content


def _is_stale_hypothesis(item: MemoryItem, now: datetime | None = None) -> bool:
    if item.origin is not ClaimOrigin.AGENT_HYPOTHESIS or item.fit not in {
        ClaimFit.NOT_REVIEWED,
        ClaimFit.UNSURE,
    }:
        return False
    reviewed = datetime.fromisoformat(item.last_reviewed_at or item.last_seen_at)
    return (now or _now()) - reviewed >= timedelta(days=DEFAULT_STALE_HYPOTHESIS_DAYS)


def _context_claim_score(item: ContextClaim) -> float:
    semantic = max(0.0, item.semantic_relevance or 0.0)
    return 0.7 * semantic + 0.3 * item.lexical_relevance


# Kana, CJK ideographs and Thai are written without spaces between words.
_UNSPACED_SCRIPT = re.compile("[\u3040-\u30ff\u3400-\u9fff\u0e00-\u0e7f]")
# Compact bilingual EN/IT function-word stopwords: removes high-frequency glue words while
# keeping short content nouns/entities such as "dad", "mom", "job", "age", "ore", "zio".
_STOPWORDS = frozenset(
    {
        # English function words
        "a",
        "an",
        "the",
        "and",
        "or",
        "but",
        "if",
        "in",
        "on",
        "at",
        "to",
        "of",
        "by",
        "as",
        "for",
        "from",
        "with",
        "into",
        "onto",
        "over",
        "under",
        "about",
        "after",
        "before",
        "between",
        "through",
        "during",
        "above",
        "below",
        "up",
        "down",
        "out",
        "off",
        "is",
        "am",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "have",
        "has",
        "had",
        "do",
        "does",
        "did",
        "will",
        "would",
        "shall",
        "should",
        "can",
        "could",
        "may",
        "might",
        "must",
        "not",
        "no",
        "nor",
        "so",
        "than",
        "that",
        "this",
        "these",
        "those",
        "then",
        "there",
        "here",
        "when",
        "where",
        "what",
        "which",
        "who",
        "whom",
        "whose",
        "why",
        "how",
        "it",
        "its",
        "he",
        "him",
        "his",
        "she",
        "her",
        "hers",
        "they",
        "them",
        "their",
        "theirs",
        "we",
        "us",
        "our",
        "ours",
        "you",
        "your",
        "yours",
        "me",
        "my",
        "mine",
        "all",
        "any",
        "both",
        "each",
        "more",
        "most",
        "some",
        "such",
        "only",
        "very",
        "just",
        "also",
        "too",
        "don",
        "doesn",
        "didn",
        "won",
        "wouldn",
        "couldn",
        "shouldn",
        "isn",
        "aren",
        "wasn",
        "weren",
        "hasn",
        "haven",
        "hadn",
        "ll",
        "ve",
        "re",
        # Italian function words
        "il",
        "lo",
        "la",
        "gli",
        "le",
        "un",
        "uno",
        "una",
        "di",
        "del",
        "dello",
        "della",
        "dei",
        "degli",
        "delle",
        "al",
        "allo",
        "alla",
        "ai",
        "agli",
        "alle",
        "da",
        "dal",
        "dallo",
        "dalla",
        "dai",
        "dagli",
        "dalle",
        "nel",
        "nello",
        "nella",
        "nei",
        "negli",
        "nelle",
        "con",
        "su",
        "sul",
        "sullo",
        "sulla",
        "sui",
        "sugli",
        "sulle",
        "per",
        "tra",
        "fra",
        "ed",
        "od",
        "ma",
        "però",
        "se",
        "che",
        "chi",
        "cui",
        "come",
        "dove",
        "quando",
        "quanto",
        "quanti",
        "quante",
        "quale",
        "quali",
        "perché",
        "perche",
        "non",
        "si",
        "sì",
        "ci",
        "vi",
        "ne",
        "mi",
        "ti",
        "li",
        "te",
        "sé",
        "io",
        "tu",
        "lui",
        "lei",
        "noi",
        "voi",
        "loro",
        "mio",
        "mia",
        "miei",
        "mie",
        "tuo",
        "tua",
        "tuoi",
        "tue",
        "suo",
        "sua",
        "suoi",
        "sue",
        "nostro",
        "nostra",
        "vostro",
        "vostra",
        "questo",
        "questa",
        "questi",
        "queste",
        "quello",
        "quella",
        "quelli",
        "quelle",
        "quest",
        "quell",
        "sono",
        "sei",
        "siamo",
        "siete",
        "era",
        "ero",
        "erano",
        "stato",
        "stata",
        "stati",
        "state",
        "ho",
        "hai",
        "ha",
        "abbiamo",
        "avete",
        "hanno",
        "avevo",
        "aveva",
        "essere",
        "avere",
        "più",
        "piu",
        "molto",
        "poco",
        "tutto",
        "tutti",
        "tutte",
        "anche",
        "ancora",
        "già",
        "gia",
        "poi",
        "qui",
        "qua",
        "lì",
        "là",
        "dell",
        "nell",
        "sull",
        "dall",
    }
)


def _aad(table: str, pk: str | int, extra: str | None = None) -> bytes:
    """Canonical Associated Authenticated Data binding ciphertext to its row, table, and role."""
    if extra is not None:
        return f"filo:v2:{table}:{pk}:{extra}".encode()
    return f"filo:v2:{table}:{pk}".encode()


def _token_list(text: str) -> list[str]:
    normalized = _fold_apostrophes(text)
    tokens = [
        token
        for token in re.findall(r"\w+", normalized)
        if len(token) >= 2 and token not in _STOPWORDS
    ]
    if _UNSPACED_SCRIPT.search(normalized):
        characters = "".join(
            character
            for character in normalized
            if unicodedata.category(character)[0] in {"L", "M", "N"}
        )
        tokens.extend(characters[index : index + 2] for index in range(max(0, len(characters) - 1)))
    return tokens


def _tokens(text: str) -> set[str]:
    return set(_token_list(text))


def _lexical_score(query: str, text: str) -> int:
    return len(_tokens(query) & _tokens(text))


def _hybrid_text_score(query: str, text: str, semantic_score: float | None) -> float:
    lexical = min(_lexical_score(query, text), 3) / 3
    if semantic_score is None:
        return lexical
    return (0.7 * max(0.0, semantic_score)) + (0.3 * lexical)


def _bm25_scores[KeyT](
    query: str, docs: dict[KeyT, list[str]]
) -> tuple[dict[KeyT, float], dict[KeyT, set[str]], dict[str, int], int]:
    """Compute Okapi BM25 scores over an in-memory candidate mapping."""
    total_docs = len(docs)
    query_tokens = _tokens(query)
    if not total_docs or not query_tokens:
        return {}, {}, {}, total_docs
    tfs: dict[KeyT, Counter[str]] = {doc_id: Counter(tokens) for doc_id, tokens in docs.items()}
    total_len = sum(len(tokens) for tokens in docs.values())
    avgdl = (total_len / total_docs) if total_len else 1.0
    if avgdl <= 0.0:
        avgdl = 1.0
    dfs: dict[str, int] = {}
    for token in query_tokens:
        df = sum(1 for counts in tfs.values() if token in counts)
        if df:
            dfs[token] = df
    scores: dict[KeyT, float] = {}
    matched: dict[KeyT, set[str]] = {}
    for doc_id, counts in tfs.items():
        dl = len(docs[doc_id])
        score = 0.0
        hit: set[str] = set()
        for token, df in dfs.items():
            tf = counts.get(token, 0)
            if not tf:
                continue
            idf = math.log((total_docs - df + 0.5) / (df + 0.5) + 1.0)
            denom = tf + BM25_K1 * (1.0 - BM25_B + BM25_B * (dl / avgdl))
            score += idf * (tf * (BM25_K1 + 1.0)) / denom
            hit.add(token)
        if hit:
            scores[doc_id] = score
            matched[doc_id] = hit
    return scores, matched, dfs, total_docs


def _bm25_passes(
    bm25: float,
    matched_terms: set[str],
    dfs: dict[str, int],
    total_docs: int,
    query_entities: set[str],
) -> bool:
    """Compound BM25 acceptance gate.

    Requires at least two matched content terms above a small fixed BM25 floor, or a single
    rare high-IDF entity match, preventing 1-word stopword/common-word flooding while preserving
    recurring primary topics, small corpora, and exact proper-noun recall.
    """
    if bm25 <= 0.0 or not matched_terms or total_docs <= 0:
        return False
    if len(matched_terms) >= MIN_LEXICAL_OVERLAP:
        return bm25 >= BM25_MULTI_TERM_FLOOR
    # Single-term match: allow only a rare high-IDF entity (proper noun or rare distinctive token).
    (token,) = tuple(matched_terms)
    df = dfs.get(token, total_docs)
    if token in query_entities and df <= max(2, int(total_docs * 0.05)):
        return True
    idf = math.log((total_docs - df + 0.5) / (df + 0.5) + 1.0)
    return (
        total_docs >= 5
        and df <= max(2, int(total_docs * 0.05))
        and idf >= BM25_RARE_ENTITY_IDF
        and (len(token) >= 6 or any(ch.isdigit() for ch in token))
        and bm25 >= BM25_RARE_ENTITY_IDF * 0.75
    )


def _fuse_rrf[KeyT](
    ids: Sequence[KeyT],
    semantic_scores: dict[KeyT, float],
    bm25_scores: dict[KeyT, float],
    *,
    bm25_eligible: set[KeyT] | None = None,
    timestamps: dict[KeyT, str] | None = None,
    now: datetime | None = None,
) -> dict[KeyT, float]:
    """Fuse dense and BM25 rankings with RRF (k=60) and a mild recency tie-breaker."""
    if not ids:
        return {}
    dense_sorted = sorted(
        (item for item in ids if semantic_scores.get(item, 0.0) > 0.0),
        key=lambda item: semantic_scores[item],
        reverse=True,
    )
    bm25_pool = [
        item
        for item in ids
        if bm25_scores.get(item, 0.0) > 0.0 and (bm25_eligible is None or item in bm25_eligible)
    ]
    bm25_sorted = sorted(bm25_pool, key=lambda item: bm25_scores[item], reverse=True)
    dense_rank = {item: rank for rank, item in enumerate(dense_sorted, start=1)}
    bm25_rank = {item: rank for rank, item in enumerate(bm25_sorted, start=1)}
    reference = now or _now()
    fused: dict[KeyT, float] = {}
    for item in ids:
        score = 0.0
        if item in dense_rank:
            score += 1.0 / (RRF_K + dense_rank[item])
        if item in bm25_rank:
            score += 1.0 / (RRF_K + bm25_rank[item])
        if timestamps and item in timestamps:
            with suppress(ValueError):
                moment = datetime.fromisoformat(timestamps[item])
                if moment.tzinfo is None:
                    moment = moment.replace(tzinfo=UTC)
                age_days = max(0.0, (reference - moment).total_seconds() / 86_400.0)
                score += 0.00015 / (1.0 + age_days / 30.0)
        fused[item] = score
    return fused


def _parse_time_bound(value: str, *, end_of_day: bool) -> datetime:
    cleaned = value.strip()
    if len(cleaned) == 10 and re.fullmatch(r"\d{4}-\d{2}-\d{2}", cleaned):
        dt = datetime.fromisoformat(cleaned).replace(tzinfo=UTC)
        if end_of_day:
            return dt.replace(hour=23, minute=59, second=59, microsecond=999999)
        return dt
    dt = datetime.fromisoformat(cleaned)
    return dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)


def _in_time_range(
    iso_timestamp: str, since_dt: datetime | None, until_dt: datetime | None
) -> bool:
    if since_dt is None and until_dt is None:
        return True
    dt = datetime.fromisoformat(iso_timestamp)
    dt = dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)
    if since_dt is not None and dt < since_dt:
        return False
    return not (until_dt is not None and dt > until_dt)


def _time_range_overlaps(
    start_iso: str,
    end_iso: str,
    since_dt: datetime | None,
    until_dt: datetime | None,
) -> bool:
    if since_dt is None and until_dt is None:
        return True
    start = datetime.fromisoformat(start_iso)
    end = datetime.fromisoformat(end_iso)
    start = start.replace(tzinfo=UTC) if start.tzinfo is None else start.astimezone(UTC)
    end = end.replace(tzinfo=UTC) if end.tzinfo is None else end.astimezone(UTC)
    if since_dt is not None and end < since_dt:
        return False
    return not (until_dt is not None and start > until_dt)


def _matches_topic_term(term: str, text: str) -> bool:
    cleaned = _normalized(term)
    if not cleaned or not text:
        return False
    pattern = rf"(?<!\w){re.escape(cleaned)}(?!\w)"
    return bool(re.search(pattern, _normalized(text), flags=re.IGNORECASE))


def _matches_any_term(terms: Sequence[str], text: str) -> bool:
    return any(_matches_topic_term(term, text) for term in terms)


def _intervention_text(item: InterventionRecord) -> str:
    return " ".join(
        value
        for value in (
            item.description,
            item.prediction,
            item.planned_for,
            item.if_then_plan,
            item.context,
            item.outcome,
            item.user_appraisal,
            item.unwanted_effects,
            item.follow_up_information,
        )
        if value
    )


def _support_text(item: SupportChoice) -> str:
    return " ".join(value for value in (item.content, item.barrier, item.preference) if value)


def _session_text(item: SessionRecord) -> str:
    return " ".join([item.summary, *_reflection_values(item)])


def _unit(vector: Any) -> np.ndarray | None:
    array = np.asarray(vector, dtype=np.float32)
    norm = float(np.linalg.norm(array))
    if array.ndim != 1 or not array.size or not norm or not np.isfinite(norm):
        return None
    return array / norm


def _near_duplicate(left: str, right: str) -> bool:
    if set(re.findall(r"\d+", left)) != set(re.findall(r"\d+", right)):
        return False
    if _has_broad_negation(left) != _has_broad_negation(right):
        return False
    if _claim_named_tokens(left) != _claim_named_tokens(right):
        return False
    normalized_left = " ".join(re.findall(r"\w+", left.casefold()))
    normalized_right = " ".join(re.findall(r"\w+", right.casefold()))
    return SequenceMatcher(None, normalized_left, normalized_right).ratio() >= 0.9


def _claims_conflict(left: str, right: str) -> bool:
    overlap = _lexical_score(left, right)
    if overlap == 0:
        return False
    different_numbers = set(re.findall(r"\d+", left)) != set(re.findall(r"\d+", right))
    opposite_negation = _has_negation(left) != _has_negation(right)
    distinct_names = _claim_named_tokens(left) != _claim_named_tokens(right)
    return different_numbers or opposite_negation or distinct_names


_SENTENCE_START = re.compile(r"(?:^|[.!?\n\r])[\s\"'\u201c\u2018(\[]*$")
_NAMED_IGNORED = frozenset({"I", "The", "A", "An", "My", "Il", "Lo", "La", "Un", "Una", "Io", "Mi"})
_NON_ENTITY_SINGLE_WORDS = frozenset(
    {
        "today",
        "yesterday",
        "tomorrow",
        "actually",
        "really",
        "maybe",
        "sometimes",
        "lately",
        "recently",
        "oggi",
        "ieri",
        "domani",
        "forse",
        "sento",
        "credo",
        "penso",
        "vorrei",
        "voglio",
        "sempre",
        "spesso",
    }
)


def _claim_named_tokens(value: str) -> set[str]:
    names: set[str] = set()
    for match in re.finditer(r"\b[A-ZÀ-ÖØ-Þ][A-Za-zÀ-ÖØ-öø-ÿ'-]+\b", value):
        token = match.group(0)
        if token in _NAMED_IGNORED:
            continue
        folded = token.casefold()
        if folded in _STOPWORDS or folded.split("'", 1)[0] == "i":
            continue
        names.add(folded)
    return names


def _named_tokens(value: str) -> set[str]:
    """Extract capitalized query entity tokens, ignoring sentence-initial non-entity starters."""
    word_matches = re.findall(r"[A-Za-zÀ-ÖØ-öø-ÿ'-]+", value)
    single_word = len(word_matches) == 1
    names: set[str] = set()
    for match in re.finditer(r"\b[A-ZÀ-ÖØ-Þ][A-Za-zÀ-ÖØ-öø-ÿ'-]+\b", value):
        token = match.group(0)
        if token in _NAMED_IGNORED:
            continue
        folded = token.casefold()
        if folded in _STOPWORDS or folded.split("'", 1)[0] == "i":
            continue
        if _SENTENCE_START.search(value[: match.start()]) and (
            not single_word or folded in _NON_ENTITY_SINGLE_WORDS
        ):
            continue
        names.add(folded)
    return names


_APOSTROPHES = str.maketrans({"\u2019": "'", "\u02bc": "'", "\u00b4": "'"})

# `\w+n't` covers every English contraction at once, including the ones an explicit list keeps
# missing: don't, won't, haven't, wouldn't, shouldn't.
_NEGATION = re.compile(r"\b(non|not|never|cannot|no|\w+n't)\b")
# "mai" belongs here rather than with plain negation: "meglio che mai" is an ordinary positive
# statement, and treating it as a contradiction marker would invent conflicts between claims.
_WEAK_NEGATION = re.compile(
    r"\b(mai|none|nothing|nobody|without|hardly|rarely|neither|nor|niente|nulla|nessun|"
    r"nessuno|nessuna|senza|né|neanche|nemmeno|neppure)\b"
)


def _has_negation(value: str) -> bool:
    """Detect plain sentence negation.

    Deliberately narrow. This decides whether two claims contradict each other, and words like
    "senza" or "without" appear in ordinary positive statements — "dormo bene senza problemi" is
    not the negation of "dormo bene".
    """
    return bool(_NEGATION.search(_fold_apostrophes(value)))


def _fold_apostrophes(value: str) -> str:
    """Case-fold and normalise typographic apostrophes before matching negation.

    Phones and messaging apps substitute U+2019 by default, which would otherwise hide every
    English contraction from these patterns while leaving the text visually identical.
    """
    return value.casefold().translate(_APOSTROPHES)


def _has_broad_negation(value: str) -> bool:
    """Detect any polarity marker, including ones that only weaken a statement.

    Used where a missed negation is worse than a spurious one: deciding whether a shortened
    restatement still says what the user said.
    """
    return _negation_count(value) > 0


def _negation_count(value: str) -> int:
    """Count polarity markers rather than merely detecting one.

    A clause can negate twice — "non bevo alcol e non fumo" — and dropping one marker inverts a
    conjunct while leaving the sentence negative overall, which a boolean check would wave through.
    """
    folded = _fold_apostrophes(value)
    return len(_NEGATION.findall(folded)) + len(_WEAK_NEGATION.findall(folded))


def _supported_quote(quote: str | None, evidence: str) -> bool:
    if not quote:
        return False
    return _normalized(quote).casefold() in _normalized(evidence).casefold()


# Coordinating conjunctions and dashes divide clauses as surely as punctuation does. Without them
# "bevo alcol" could be quoted out of "non bevo alcol e non fumo", where the conjunct it belongs to
# is negative even though the sentence keeps a negation either way.
_CLAUSE_BOUNDARY = re.compile(
    r"[.!?;,\n]|\s[-\u2013\u2014]\s|\b(?:e|ed|o|oppure|ma|per\u00f2|and|or|but)\b",
    flags=re.IGNORECASE,
)


def quote_keeps_clause_polarity(quote: str, evidence: str) -> bool:
    """Reject a quote mined out of the clause that negated it.

    "è insonnia cronica" is a genuine substring of "non è insonnia cronica, è solo stress", so
    being an exact quote is not by itself enough to make it something the user said. A quote
    spanning several clauses is checked one fragment at a time against the clause it came from,
    since a partial leading fragment can shed the words that qualified it.
    """
    clauses = [clause for clause in _CLAUSE_BOUNDARY.split(_normalized(evidence)) if clause.strip()]
    for fragment in _CLAUSE_BOUNDARY.split(_normalized(quote)):
        if not fragment.strip():
            continue
        source = next(
            (clause for clause in clauses if fragment.strip().casefold() in clause.casefold()),
            None,
        )
        if source is not None and _negation_count(source) != _negation_count(fragment):
            return False
    return True


def _evidence_quality(content: str, quote: str) -> EvidenceQuality:
    """Classify a claim by whether its content repeats its evidence quote verbatim.

    The quote itself is validated against the current message by the caller, so a paraphrase is
    still anchored to words the user actually wrote.
    """
    if _normalized(content).casefold() == _normalized(quote).casefold():
        return EvidenceQuality.EXACT_QUOTE
    return EvidenceQuality.GROUNDED_PARAPHRASE


def is_grounded_paraphrase(content: str, quote: str) -> bool:
    """Check that a restatement only drops and reorders the words of its quote.

    Restating is extractive rather than generative: the content must be a subsequence of the
    quote, so it may only drop words and never reorder or substitute them. Allowing any subset
    would let a reordering invert exactly what the user denied — "non è insonnia cronica, è solo
    stress" rearranges into "non è solo stress, è insonnia cronica" using the same words.

    Polarity is checked separately, because dropping one word is enough to reverse it. A quote
    whose clauses do not agree in polarity cannot be shortened at all: dropping across the boundary
    would attach the negation of one clause to the verb of another, turning "non voglio dormire,
    voglio lavorare" into "non voglio lavorare".
    """
    content_words = re.findall(r"\w+", _normalized(content).casefold())
    quote_words = re.findall(r"\w+", _normalized(quote).casefold())
    remaining = iter(quote_words)
    return (
        len(quote_words) >= MIN_PARAPHRASE_QUOTE_WORDS
        and len(content_words) <= len(quote_words)
        and _has_uniform_polarity(quote)
        and all(word in remaining for word in content_words)
        and _negation_count(content) == _negation_count(quote)
    )


def _has_uniform_polarity(value: str) -> bool:
    clauses = [clause for clause in _CLAUSE_BOUNDARY.split(value) if clause.strip()]
    return len({_has_broad_negation(clause) for clause in clauses}) <= 1


def _require_grounded_paraphrase(content: str, quote: str, subject: str) -> None:
    if _evidence_quality(content, quote) is EvidenceQuality.EXACT_QUOTE:
        return
    if not is_grounded_paraphrase(content, quote):
        raise ValueError(
            f"A restatement of {subject} must stay inside its quote: no added number or name, "
            "no changed negation, no more words than the quote, and a quote of at least "
            f"{MIN_PARAPHRASE_QUOTE_WORDS} words."
        )


def _require_quoted_aliases(aliases: list[str], evidence: str | None) -> None:
    """Hold retrieval aliases to the same standard as content.

    Aliases never surface as claim text, but they are durable, they steer lexical retrieval, and
    nothing else constrains them — an alias saying the opposite of its claim would pull that claim
    into exactly the conversations it contradicts.
    """
    for alias in aliases:
        if evidence is None or not _supported_quote(alias, evidence):
            raise ValueError("Each alias must be an exact quote from the current message.")
        if not quote_keeps_clause_polarity(alias, evidence):
            raise ValueError("An alias may not quote across the negation that qualified it.")


def _require_consent_quote(quote: str | None, evidence: str | None) -> None:
    """Hold consent to the same standard as every other durable quote.

    Consent is the one field where a mined quote is worst: "sono d'accordo a provare l'esercizio"
    lifted out of "non sono d'accordo a provare l'esercizio" records a refusal as agreement.
    """
    if not quote:
        return
    if evidence is None:
        raise ValueError("An intervention consent quote requires the message it came from.")
    if not _supported_quote(quote, evidence):
        raise ValueError("An intervention consent quote must come from the current message.")
    if not quote_keeps_clause_polarity(quote, evidence):
        raise ValueError("Consent may not be quoted across the negation that qualified it.")


def _replace_derived(value: str, old: str, new: str) -> str:
    """Replace superseded wording, without rewriting text that is already the replacement.

    A replacement routinely contains the wording it replaces — every correction by negation does,
    turning "I drink coffee late" into "I do not drink coffee late". Substituting blindly would
    then match inside the text just written and duplicate it, so occurrences of the replacement
    are held aside while the rest of the value is rewritten.
    """
    if new:
        segments = re.split(f"({re.escape(new)})", value, flags=re.IGNORECASE)
        rewritten = "".join(
            segment if index % 2 else re.sub(re.escape(old), new, segment, flags=re.IGNORECASE)
            for index, segment in enumerate(segments)
        ).strip()
    else:
        rewritten = re.sub(re.escape(old), new, value, flags=re.IGNORECASE).strip()
    if rewritten != value:
        return rewritten
    if new and _normalized(new).casefold() in _normalized(value).casefold():
        # Already carries the replacement, from an earlier wording of the same correction. The
        # lexical fallback would read the overlap as stale text and discard a correct field.
        return value
    if _lexical_score(old, value) >= 2:
        return ""
    return value


def _current_support(item: MemoryItem) -> list[EvidenceRef]:
    """A claim's supporting references whose wording a correction has not superseded."""
    superseded = {wording.casefold() for wording in item.superseded_content}
    return [
        reference
        for reference in item.evidence
        if reference.relation is EvidenceRelation.SUPPORTS
        and (reference.quote or "").casefold() not in superseded
    ]


def _has_session_reflection(session: SessionRecord) -> bool:
    return bool(session.summary) or any(
        getattr(session, field_name) for field_name in SESSION_REFLECTION_LIST_FIELDS
    )


def _clear_session_reflection(session: SessionRecord) -> None:
    session.summary = ""
    for field_name in SESSION_REFLECTION_LIST_FIELDS:
        setattr(session, field_name, [])


def _reflection_values(session: SessionRecord) -> list[str]:
    return [
        value
        for field_name in SESSION_REFLECTION_LIST_FIELDS
        for value in getattr(session, field_name)
    ]


def _context_session(session: SessionRecord, relevance: float | None) -> ContextSession:
    return ContextSession(
        id=session.id,
        started_at=session.started_at,
        ended_at=session.ended_at,
        summary=session.summary,
        themes=session.themes,
        meaningful_changes=session.meaningful_changes,
        outcomes=session.outcomes,
        unwanted_effects=session.unwanted_effects,
        process_feedback=session.process_feedback,
        support_choices=session.support_choices,
        risk_notes=session.risk_notes,
        semantic_relevance=relevance,
    )


def _elapsed(delta: timedelta) -> str:
    """Coarse elapsed time for the model; the absolute dates sit beside it in the envelope."""
    seconds = max(0, int(delta.total_seconds()))
    for unit, size in (("day", 86_400), ("hour", 3_600), ("minute", 60)):
        if seconds >= size:
            count = seconds // size
            return f"{count} {unit}{'s' if count != 1 else ''}"
    return "less than a minute"


def _is_relevant(
    lexical_overlap: int, semantic: float | None, floor: float = MIN_SEMANTIC_RELEVANCE
) -> bool:
    return (semantic is not None and semantic >= floor) or lexical_overlap >= MIN_LEXICAL_OVERLAP


def _carries(wording: str, text: str) -> bool:
    """Whether text repeats a wording, verbatim or with most of its content words."""
    if _supported_quote(wording, text):
        return True
    wanted = _tokens(wording)
    if len(wanted) < 3:
        return False
    return len(wanted & _tokens(text)) / len(wanted) >= ROUND_CARRY_COVERAGE


_MONTHS = {
    name: number
    for number, names in enumerate(
        (
            ("january", "gennaio"),
            ("february", "febbraio"),
            ("march", "marzo"),
            ("april", "aprile"),
            ("may", "maggio"),
            ("june", "giugno"),
            ("july", "luglio"),
            ("august", "agosto"),
            ("september", "settembre"),
            ("october", "ottobre"),
            ("november", "novembre"),
            ("december", "dicembre"),
        ),
        start=1,
    )
    for name in names
}
_SEASONS = {
    "spring": "spring",
    "primavera": "spring",
    "summer": "summer",
    "estate": "summer",
    "autumn": "autumn",
    "fall": "autumn",
    "autunno": "autumn",
    "winter": "winter",
    "inverno": "winter",
}
_SEASON_START_MONTH = {"spring": 3, "summer": 6, "autumn": 9, "winter": 12}
_MONTH_NAME = "|".join(_MONTHS)
_DAY_ANCHOR = re.compile(
    r"\b\d{4}-\d{2}-\d{2}\b|\b\d{1,2}/\d{1,2}(?:/\d{2,4})?\b"
    rf"|\b\d{{1,2}}\s+(?:di\s+)?(?:{_MONTH_NAME})\b|\b(?:{_MONTH_NAME})\s+\d{{1,2}}\b"
    r"|\b(?:yesterday|today|tonight|ieri|oggi|stamattina|stasera|stanotte)\b"
    r"|\b(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday|luned[iì]|marted[iì]"
    r"|mercoled[iì]|gioved[iì]|venerd[iì]|sabato|domenica)\b"
    r"|\b\d+\s+(?:days?|giorni)\s+(?:ago|fa)\b"
)
_MONTH_ANCHOR = re.compile(
    rf"\b(?:{_MONTH_NAME})\b|\b\d{{4}}-\d{{2}}\b"
    r"|\b(?:last|this)\s+month\b|\bmese\s+scorso\b|\bquesto\s+mese\b"
    r"|\b\d+\s+(?:months?|mesi)\s+(?:ago|fa)\b"
)
_SEASON_ANCHOR = re.compile(rf"\b(?:{'|'.join(_SEASONS)})\b")
_YEAR_ANCHOR = re.compile(
    r"\b\d{4}\b|\b(?:last|this)\s+year\b|\banno\s+scorso\b|\bquest'anno\b"
    r"|\b\d+\s+(?:years?|anni)\s+(?:ago|fa)\b"
)
_PRECISION_RANK = {
    TimePrecision.YEAR: 0,
    TimePrecision.SEASON: 1,
    TimePrecision.MONTH: 2,
    TimePrecision.DAY: 3,
}


def _supported_precision(quote: str) -> TimePrecision | None:
    """The finest precision a time expression itself carries, or None if it dates nothing.

    "Lately" or "for a while" carry no date at all, "last spring" a season, "in March" a month.
    A recorded precision may be coarser than this, never finer.
    """
    folded = _fold_apostrophes(quote)
    for precision, anchor in (
        (TimePrecision.DAY, _DAY_ANCHOR),
        (TimePrecision.MONTH, _MONTH_ANCHOR),
        (TimePrecision.SEASON, _SEASON_ANCHOR),
        (TimePrecision.YEAR, _YEAR_ANCHOR),
    ):
        if anchor.search(folded):
            return precision
    return None


def _period_start(expression: TimeExpression) -> datetime:
    value = expression.value or ""
    year = int(value[:4])
    if expression.precision is TimePrecision.DAY:
        return datetime.strptime(value, "%Y-%m-%d").replace(tzinfo=UTC)
    if expression.precision is TimePrecision.MONTH:
        return datetime(year, int(value[5:7]), 1, tzinfo=UTC)
    if expression.precision is TimePrecision.SEASON:
        return datetime(year, _SEASON_START_MONTH[value[5:]], 1, tzinfo=UTC)
    return datetime(year, 1, 1, tzinfo=UTC)


def time_expression_problem(
    expression: TimeExpression, evidence: str, message_time: datetime
) -> str | None:
    """Explain why a time expression cannot be recorded, or return None if it can.

    Shared by the conversation tool and the extractor, where the model can retry, and the
    store, where it is the backstop. The value may only resolve what the quote says, against
    the date of the message that said it.
    """
    if not _supported_quote(expression.quote, evidence):
        return "valid_from.quote must be an exact span of the current user message."
    if not quote_keeps_clause_polarity(expression.quote, evidence):
        return "valid_from.quote may not be taken out of the negation that qualified it."
    supported = _supported_precision(expression.quote)
    if supported is None:
        return (
            "valid_from.quote names no date, month, season or year; leave valid_from unset "
            "for a vague phrase such as 'lately'."
        )
    if _PRECISION_RANK[expression.precision] > _PRECISION_RANK[supported]:
        return (
            f"valid_from.precision {expression.precision.value} is finer than the quote "
            f"supports ({supported.value}); use {supported.value} or coarser."
        )
    if expression.value is None:
        return None
    folded = _fold_apostrophes(expression.quote)
    message_date = message_time.astimezone(UTC) if message_time.tzinfo else message_time
    message_date = message_date.replace(tzinfo=UTC)
    if _period_start(expression) > message_date:
        return "valid_from.value lies after the message that dated it."
    months = {number for name, number in _MONTHS.items() if re.search(rf"\b{name}\b", folded)}
    if (
        months
        and expression.precision in {TimePrecision.MONTH, TimePrecision.DAY}
        and int(expression.value[5:7]) not in months
    ):
        return "valid_from.value must keep the month the user named."
    seasons = {season for name, season in _SEASONS.items() if re.search(rf"\b{name}\b", folded)}
    if (
        seasons
        and expression.precision is TimePrecision.SEASON
        and expression.value[5:] not in seasons
    ):
        return "valid_from.value must keep the season the user named."
    if re.search(r"\b\d{4}\b", folded):
        return None
    year = int(expression.value[:4])
    ago = re.search(r"\b(\d+)\s+(?:years?|anni)\s+(?:ago|fa)\b", folded)
    if ago:
        expected = {message_date.year - int(ago.group(1))}
    elif re.search(r"\blast\s+year\b|\banno\s+scorso\b", folded):
        expected = {message_date.year - 1}
    elif re.search(r"\bthis\s+year\b|\bquest'anno\b", folded):
        expected = {message_date.year}
    else:
        # A relative expression without a year ("last spring", "in March") resolves against the
        # message date: this year or the one before, never an arbitrary one.
        expected = {message_date.year, message_date.year - 1}
    if year not in expected:
        return "valid_from.value must resolve the quote against the message date."
    relative_days = {"yesterday": 1, "ieri": 1, "today": 0, "oggi": 0, "tonight": 0}
    for word, offset in relative_days.items():
        if (
            re.search(rf"\b{word}\b", folded)
            and expression.precision is TimePrecision.DAY
            and expression.value != (message_date - timedelta(days=offset)).date().isoformat()
        ):
            return "valid_from.value must resolve the quote against the message date."
    return None


def _require_quoted_time(expression: TimeExpression, evidence: str, message_time: datetime) -> None:
    problem = time_expression_problem(expression, evidence, message_time)
    if problem:
        raise ValueError(problem)


def _predates_w2_5(database: sqlite3.Connection, tables: set[str]) -> bool:
    """Whether a filo-1 store holds layout W2.5 removed; checked before anything is changed.

    Only plaintext columns are read: the split arm's marker table, the removed claim kinds, and
    index rows of the per-message entity that rounds replaced earlier in filo-1.
    """
    if "pending_extractions" in tables:
        return True
    if (
        "memory_items" in tables
        and database.execute(
            "SELECT 1 FROM memory_items WHERE kind IN ('fact', 'event') LIMIT 1"
        ).fetchone()
    ):
        return True
    return "semantic_index" in tables and bool(
        database.execute(
            "SELECT 1 FROM semantic_index WHERE entity_type = 'message' LIMIT 1"
        ).fetchone()
    )


def _schema_generation(marker: bytes | None) -> int | None:
    match = SCHEMA_MARKER.fullmatch(marker or b"")
    return int(match.group(1)) if match else None


def _require_current_generation(database: sqlite3.Connection) -> None:
    """Stop a process started before an upgrade from writing the old layout into the new one."""
    (generation,) = database.execute("PRAGMA user_version").fetchone()
    if generation != SCHEMA_GENERATION:
        raise MemoryError("The data store was upgraded by a newer Filo. Restart this process.")


def _migrate_v1_to_v2(store: MemoryStore, database: sqlite3.Connection) -> None:
    """Upgrade a filo-1 Fernet store to filo-2 AES-256-GCM + HKDF + row AAD + float16 vectors."""
    tables = {
        row[0] for row in database.execute("SELECT name FROM sqlite_master WHERE type = 'table'")
    }
    legacy_hmac = lambda text: hmac.new(  # noqa: E731
        store._legacy_hash_key, text.encode(), hashlib.sha256
    ).hexdigest()

    if "state" in tables:
        for name, payload in database.execute("SELECT name, payload FROM state").fetchall():
            raw = store._decrypt_v1(payload)
            database.execute(
                "UPDATE state SET payload = ? WHERE name = ?",
                (store._encrypt(raw, aad=_aad("state", name)), name),
            )

    sessions_by_id: dict[str, SessionRecord] = {}
    if "sessions" in tables:
        for session_id, payload in database.execute("SELECT id, payload FROM sessions").fetchall():
            raw = store._decrypt_v1(payload)
            sessions_by_id[session_id] = SessionRecord.model_validate_json(raw)
            database.execute(
                "UPDATE sessions SET payload = ? WHERE id = ?",
                (store._encrypt(raw, aad=_aad("sessions", session_id)), session_id),
            )

    if "messages" in tables:
        for message_id, role, payload in database.execute(
            "SELECT id, role, payload FROM messages"
        ).fetchall():
            raw = store._decrypt_v1(payload)
            database.execute(
                "UPDATE messages SET payload = ? WHERE id = ?",
                (store._encrypt(raw, aad=_aad("messages", message_id, role)), message_id),
            )

    claims_by_id: dict[str, MemoryItem] = {}
    if "memory_items" in tables:
        for item_id, payload in database.execute("SELECT id, payload FROM memory_items").fetchall():
            raw = store._decrypt_v1(payload)
            claims_by_id[item_id] = MemoryItem.model_validate_json(raw)
            database.execute(
                "UPDATE memory_items SET payload = ? WHERE id = ?",
                (store._encrypt(raw, aad=_aad("memory_items", item_id)), item_id),
            )

    interventions_by_id: dict[str, InterventionRecord] = {}
    if "interventions" in tables:
        for record_id, payload in database.execute(
            "SELECT id, payload FROM interventions"
        ).fetchall():
            raw = store._decrypt_v1(payload)
            interventions_by_id[record_id] = InterventionRecord.model_validate_json(raw)
            database.execute(
                "UPDATE interventions SET payload = ? WHERE id = ?",
                (store._encrypt(raw, aad=_aad("interventions", record_id)), record_id),
            )

    prefs_by_id: dict[str, ProcessPreference] = {}
    if "process_preferences" in tables:
        for pref_id, payload in database.execute(
            "SELECT id, payload FROM process_preferences"
        ).fetchall():
            raw = store._decrypt_v1(payload)
            prefs_by_id[pref_id] = ProcessPreference.model_validate_json(raw)
            database.execute(
                "UPDATE process_preferences SET payload = ? WHERE id = ?",
                (store._encrypt(raw, aad=_aad("process_preferences", pref_id)), pref_id),
            )

    supports_by_id: dict[str, SupportChoice] = {}
    if "support_choices" in tables:
        for choice_id, payload in database.execute(
            "SELECT id, payload FROM support_choices"
        ).fetchall():
            raw = store._decrypt_v1(payload)
            supports_by_id[choice_id] = SupportChoice.model_validate_json(raw)
            database.execute(
                "UPDATE support_choices SET payload = ? WHERE id = ?",
                (store._encrypt(raw, aad=_aad("support_choices", choice_id)), choice_id),
            )

    if "wellbeing_checks" in tables:
        for check_id, payload in database.execute(
            "SELECT id, payload FROM wellbeing_checks"
        ).fetchall():
            raw = store._decrypt_v1(payload)
            database.execute(
                "UPDATE wellbeing_checks SET payload = ? WHERE id = ?",
                (store._encrypt(raw, aad=_aad("wellbeing_checks", check_id)), check_id),
            )

    if "telegram_outbox" in tables:
        for entry_id, payload in database.execute(
            "SELECT id, payload FROM telegram_outbox"
        ).fetchall():
            raw = store._decrypt_v1(payload)
            database.execute(
                "UPDATE telegram_outbox SET payload = ? WHERE id = ?",
                (store._encrypt(raw, aad=_aad("telegram_outbox", entry_id)), entry_id),
            )

    if "semantic_index" in tables:
        rows = database.execute(
            "SELECT entity_type, entity_id, content_hash, dimensions, payload FROM semantic_index"
        ).fetchall()
        for entity_type, entity_id, content_hash, dimensions, payload in rows:
            raw = store._decrypt_v1(payload)
            unit: np.ndarray | None = None
            if len(raw) == dimensions * 4:
                unit = _unit(np.frombuffer(raw, dtype="<f4"))
            elif len(raw) == dimensions * 2:
                unit = _unit(np.frombuffer(raw, dtype="<f2").astype(np.float32))
            new_hash: str | None = None
            if unit is not None:
                if entity_type == "round":
                    new_hash = content_hash if content_hash.startswith("round:") else None
                else:
                    entity_text: str | None = None
                    if entity_type == "claim" and entity_id in claims_by_id:
                        claim = claims_by_id[entity_id]
                        entity_text = " ".join([claim.content, *claim.aliases])
                    elif entity_type == "session" and entity_id in sessions_by_id:
                        entity_text = _session_text(sessions_by_id[entity_id])
                    elif entity_type == "intervention" and entity_id in interventions_by_id:
                        entity_text = _intervention_text(interventions_by_id[entity_id])
                    elif entity_type == "preference" and entity_id in prefs_by_id:
                        entity_text = prefs_by_id[entity_id].content
                    elif entity_type == "support" and entity_id in supports_by_id:
                        entity_text = _support_text(supports_by_id[entity_id])
                    if entity_text is not None and legacy_hmac(entity_text) == content_hash:
                        new_hash = store._content_hash(entity_text)
            if unit is None or new_hash is None:
                database.execute(
                    "DELETE FROM semantic_index WHERE entity_type = ? AND entity_id = ?",
                    (entity_type, entity_id),
                )
                continue
            packed = unit.astype("<f2").tobytes()
            database.execute(
                "UPDATE semantic_index SET content_hash = ?, payload = ? "
                "WHERE entity_type = ? AND entity_id = ?",
                (
                    new_hash,
                    store._encrypt(packed, aad=_aad("semantic_index", entity_type, entity_id)),
                    entity_type,
                    entity_id,
                ),
            )


MIGRATIONS[1] = _migrate_v1_to_v2
