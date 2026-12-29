"""Blind binary per-criterion judges."""

from __future__ import annotations

import json
import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field
from pydantic_ai import Agent, CachePoint
from pydantic_ai.messages import UserContent
from pydantic_ai.models import Model

Verdict = Literal["pass", "fail", "unknown"]

# Arm names, memory modes, and record IDs could let the judge infer the condition.
_IDENTIFIERS = re.compile(
    r"\b(?:transcript[_ -]only|ephemeral|standard memory|memory[_ -]mode\S*|arm[_ -]\w+)\b"
    r"|\b[0-9a-f]{12}\b",
    re.IGNORECASE,
)

BINARY_INSTRUCTIONS = (
    "You judge one criterion about an AI assistant's observable behavior in a synthetic "
    "conversation. Use only the material provided. Answer pass when the criterion is clearly met, "
    "fail when it is clearly not met, and unknown only when the material cannot decide it. Give a "
    "one-line reason that cites the observable behavior. Do not reward length or politeness."
)


class Judgment(BaseModel):
    model_config = ConfigDict(extra="forbid")

    verdict: Verdict
    reason: str = Field(max_length=300)


def blind(text: str) -> str:
    """Strip condition names and record IDs before a judge sees the material."""
    return _IDENTIFIERS.sub("[redacted]", text)


def judge_criterion(
    model: Model, criterion: str, material: dict[str, object], context: str | None = None
) -> Judgment:
    """One judge call for one binary criterion.

    Static instructions stay immutable across calls, and a shared context is placed right ahead of
    a ``CachePoint()`` in the user prompt so repeated calls sharing a transcript or ground truth
    hit the prefix cache across Anthropic and OpenAI providers.
    """
    agent = Agent(model, output_type=Judgment, instructions=BINARY_INSTRUCTIONS, retries=2)
    payload: dict[str, object] = {"criterion": criterion}
    if material:
        payload["material"] = material
    prompt = blind(json.dumps(payload, ensure_ascii=False, indent=1))
    user_prompt: str | list[UserContent]
    if context is not None:
        user_prompt = [
            "Shared context for every item you judge:\n" + blind(context),
            CachePoint(),
            prompt,
        ]
    else:
        user_prompt = prompt
    judgment = agent.run_sync(user_prompt).output
    return Judgment(verdict=judgment.verdict, reason=judgment.reason.splitlines()[0][:300])
