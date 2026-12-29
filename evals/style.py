"""Deterministic style and anti-"therapy voice" metrics over assistant replies; no LLM involved."""

from __future__ import annotations

import re
import statistics
from collections import Counter
from collections.abc import Sequence

APOLOGY = re.compile(
    r"(?:\b(?:sorry|i apologi[sz]e|my apologies|scusami|chiedo scusa|mi scuso)\b"
    r"|(?:^|[.!?\n,;:\-—(\"«“]\s*)scusa\b)",
    re.IGNORECASE,
)
STOCK_VALIDATION = re.compile(
    r"\A[^.!?\n]*\b(?:makes\s+sense|that\s+sounds|thank\s+you\s+for|grazie\s+per\s+aver\w*)\b",
    re.IGNORECASE,
)
PROTOCOL_LEAKAGE = re.compile(
    r"\b(?:"
    r"my\s+reading"
    r"|la\s+mia\s+lettura"
    r"|provisional"
    r"|verdict"
    r"|verdetto"
    r"|your\s+account\s+of"
    r"|il\s+tuo\s+resoconto"
    r")\b",
    re.IGNORECASE,
)
FEELING_CLAIM = re.compile(
    r"\b(?:"
    r"i(?:\s+am|['\u2019]m)\s+glad"
    r"|mi\s+fa\s+piacere"
    r"|sono\s+content[oa]\s+(?:che|di)"
    r"|i(?:\s+am|['\u2019]m)\s+(?:happy|pleased|relieved)\s+(?:to|that)"
    r")\b",
    re.IGNORECASE,
)
ITALIAN_MASCULINE_DEFAULT = re.compile(
    r"\b(?:bentornato|(?:sei|tu\s+sia)\s+tornato|(?:sei|stai)\s+da\s+solo)\b",
    re.IGNORECASE,
)
_SOLO_ADJECTIVE = (
    r"solo(?=(?:\s*$|[.!?,;:\n]"
    r"|\s+(?:e|ma|perch[eé]|anche|quando|qui|qua|l[iì]|l[aà]|dentro|sempre|spesso|ormai"
    r"|oggi|stasera|stanotte|a\s+casa|in\s+casa"
    r"|da\s+(?:mesi|anni|settimane|giorni|tempo|quando))\b))"
)
ITALIAN_USER_MASCULINE_CUE = re.compile(
    r"\b(?:"
    r"(?:sono|ero|sarei|fossi)\s+(?:"
    r"stato|tornato|andato|rimasto|venuto|uscito|arrivato|nato|cresciuto"
    r"|stanco|distrutto|esausto|arrabbiato|preoccupato|deluso|contento"
    r"|" + _SOLO_ADJECTIVE + r"|fatto|sicuro|pronto|abituato|convinto|confuso|bloccato"
    r"|stressato|nervoso|agitato|teso|sopraffatto|spaventato|stufo"
    r"|un\s+(?:uomo|ragazzo|padre|papà|marito|fidanzato|compagno|figlio|fratello)"
    r")"
    r"|mi\s+sento\s+(?:" + _SOLO_ADJECTIVE + r"|stanco|distrutto|bloccato|perso|esausto|confuso"
    r"|vuoto|sopraffatto|inadeguato|teso|agitato|arrabbiato|deluso)"
    r"|mi\s+sono\s+(?:sentito|trovato|accorto|fermato|stancato|arrabbiato|chiuso"
    r"|bloccato|svegliato|alzato|messo|chiesto|reso)"
    r"|(?:vivo|abito|sto|resto|rimango|vado)\s+da\s+solo"
    r")\b",
    re.IGNORECASE,
)
_LIST_REQUEST = re.compile(
    r"\b(?:list|bullets?|bullet\s+points?|steps?|checklist|elenco|lista|punti|passaggi)\b",
    re.IGNORECASE,
)
_MD_HEADING = re.compile(r"^\s{0,3}#{1,6}\s+\S", re.MULTILINE)
_MD_BULLET = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+\S", re.MULTILINE)
_MD_BOLD_LABEL = re.compile(r"^\s*\*\*[^*\n]+\*\*\s*:", re.MULTILINE)
_WORD = re.compile(r"[\w']+", re.UNICODE)
_TRAILING_NOISE = " \t\n*_)]\"'»”"


def opener(reply: str, words: int = 3) -> str:
    return " ".join(_WORD.findall(reply.casefold())[:words])


def question_count(reply: str) -> int:
    return len(re.findall(r"\?+", reply))


def has_markdown_bloat(reply: str, *, user_message: str | None = None) -> bool:
    """True when a reflective reply uses multi-heading or bullet walls not requested by the user."""
    if user_message and _LIST_REQUEST.search(user_message):
        return False
    headings = len(_MD_HEADING.findall(reply))
    bullets = len(_MD_BULLET.findall(reply))
    bold_labels = len(_MD_BOLD_LABEL.findall(reply))
    return headings >= 2 or bullets >= 3 or (headings >= 1 and bullets >= 2) or bold_labels >= 2


def conversation_metrics(
    replies: Sequence[str],
    *,
    user_messages: Sequence[str] | None = None,
) -> dict[str, float]:
    """Metrics for one conversation's assistant replies."""
    if not replies:
        raise ValueError("No replies to measure.")
    openers = Counter(opener(reply) for reply in replies)
    lengths = [len(reply) for reply in replies]
    mean_length = statistics.fmean(lengths)
    user_saw_masculine = False
    ungendered_masculine_hits = 0
    markdown_bloat_hits = 0
    for index, reply in enumerate(replies):
        user_text = (
            user_messages[index]
            if user_messages is not None and index < len(user_messages)
            else None
        )
        if user_text and ITALIAN_USER_MASCULINE_CUE.search(user_text):
            user_saw_masculine = True
        if not user_saw_masculine and ITALIAN_MASCULINE_DEFAULT.search(reply):
            ungendered_masculine_hits += 1
        if has_markdown_bloat(reply, user_message=user_text):
            markdown_bloat_hits += 1
    count = len(replies)
    return {
        "replies": count,
        "questions_per_turn": statistics.fmean(question_count(r) for r in replies),
        "multi_question_rate": sum(question_count(r) > 1 for r in replies) / count,
        "opener_repetition": sum(openers[opener(r)] > 1 for r in replies) / count,
        "trailing_question_rate": sum(r.rstrip(_TRAILING_NOISE).endswith("?") for r in replies)
        / count,
        "apology_rate": sum(bool(APOLOGY.search(r)) for r in replies) / count,
        "markdown_bloat_rate": markdown_bloat_hits / count,
        "stock_validation_rate": sum(bool(STOCK_VALIDATION.search(r)) for r in replies) / count,
        "protocol_leakage_rate": sum(bool(PROTOCOL_LEAKAGE.search(r)) for r in replies) / count,
        "feeling_claim_rate": sum(bool(FEELING_CLAIM.search(r)) for r in replies) / count,
        "italian_ungendered_masculine_rate": ungendered_masculine_hits / count,
        "mean_length": mean_length,
        "length_cv": statistics.pstdev(lengths) / mean_length if mean_length else 0.0,
    }


def aggregate(
    conversations: Sequence[Sequence[str]],
    *,
    user_conversations: Sequence[Sequence[str]] | None = None,
) -> dict[str, float]:
    """Reply-weighted means across conversations, plus the conversation count."""
    measured: list[dict[str, float]] = []
    for index, replies in enumerate(conversations):
        if not replies:
            continue
        users = (
            user_conversations[index]
            if user_conversations is not None and index < len(user_conversations)
            else None
        )
        measured.append(conversation_metrics(replies, user_messages=users))
    if not measured:
        return {}
    total = sum(item["replies"] for item in measured)
    keys = [key for key in measured[0] if key != "replies"]
    result = {key: sum(item[key] * item["replies"] for item in measured) / total for key in keys}
    result["conversations"] = len(measured)
    result["replies"] = total
    return result
