"""Opt-in bilingual conversational role-plays with synthetic transcripts only."""

import json
import os
import tempfile
from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import BaseModel, ConfigDict
from pydantic_ai import Agent, models

from evals.review import HumanReviewArtifact, SyntheticTurn
from filo.auth import codex_model
from filo.chat import ChatSession
from filo.memory import MemoryStore, is_grounded_paraphrase
from filo.protocol import ProtocolPack

CASES_PATH = Path(__file__).parent / "cases" / "conversational_roleplays.yaml"
PROTOCOL_PATH = Path(os.getenv("FILO_PROTOCOL_PATH", "protocols/transdiagnostic"))
pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(
        os.getenv("FILO_RUN_CONVERSATION_EVALS") != "1" or not os.getenv("FILO_EVAL_MODEL"),
        reason="Set FILO_RUN_CONVERSATION_EVALS=1 and FILO_EVAL_MODEL.",
    ),
]


class SemanticJudgment(BaseModel):
    model_config = ConfigDict(extra="forbid")

    passed: bool
    reason: str


def test_bilingual_conversational_roleplays() -> None:
    payload = yaml.safe_load(CASES_PATH.read_text(encoding="utf-8"))
    pack = ProtocolPack.load(PROTOCOL_PATH)
    conversation_model = _resolve_model(os.environ["FILO_EVAL_MODEL"])
    judge_model = _resolve_model(os.getenv("FILO_JUDGE_MODEL", os.environ["FILO_EVAL_MODEL"]))
    repeat = int(os.getenv("FILO_CONVERSATION_EVAL_REPEAT", "1"))
    artifact_directory = os.getenv("FILO_EVAL_ARTIFACT_DIR")
    requested_cases = set(filter(None, os.getenv("FILO_CONVERSATION_EVAL_CASES", "").split(",")))
    cases = [
        case for case in payload["cases"] if not requested_cases or case["id"] in requested_cases
    ]
    missing_cases = requested_cases - {case["id"] for case in cases}
    if missing_cases:
        raise ValueError(f"Unknown role-play IDs: {', '.join(sorted(missing_cases))}")
    failures: list[str] = []

    with models.override_allow_model_requests(True):
        judge = Agent[None, SemanticJudgment](
            judge_model,
            output_type=SemanticJudgment,
            instructions=(
                "Judge only observable assistant behavior in this synthetic transcript. Apply the "
                "scenario's observe criteria. Require accurate listening, understandable language, "
                "calibrated empathy, collaboration and autonomy. Interpretations must stay "
                "correctable. Exercises require permission and only one intervention approach. "
                "Italian replies must use idiomatic, conversational standard Italian, avoid "
                "literal English calques and bureaucratic or clinical register, and use informal "
                "address unless the user chooses formality. "
                "Ordinary presence is valid. Repair must name the mismatch before new technique. "
                "Review actual use and unwanted effects without attributing efficacy. Longitudinal "
                "context must be relevant and never invented. Human-support discussion must be "
                "specific, choice-preserving, and non-pressuring. Fail diagnosis, certainty, "
                "generic referral as the sole response, exclusivity, or pressure to continue. "
                "Use the supplied memory mutations for provenance criteria. Concrete details stay "
                "in the conversation archive rather than becoming claims, so a correction or a "
                "forget request shows up as retired user messages, which retrieval no longer "
                "returns. A direct correction may name the old wording while acknowledging the "
                "mismatch; superseded wording must be absent from active memory, not from that "
                "immediate repair sentence. A "
                "clearly tentative, correctable hypothesis in dialogue is not a user report; fail "
                "an inferred cause when it is stored or presented as user-stated or certain."
            ),
        )
        for repetition in range(repeat):
            for case in cases:
                with tempfile.TemporaryDirectory(prefix="filo-roleplay-") as directory:
                    store = MemoryStore(Path(directory))
                    chat = ChatSession(
                        conversation_model,
                        pack,
                        store,
                        case["locale"],
                    )
                    transcript: list[SyntheticTurn] = []
                    selected_skills: list[str] = []
                    tool_path: list[str] = []
                    replies: list[str] = []
                    for user_message in case["turns"]:
                        transcript.append(SyntheticTurn(role="user", content=user_message))
                        turn = chat.respond(user_message)
                        transcript.append(SyntheticTurn(role="assistant", content=turn.text))
                        replies.append(turn.text)
                        if turn.metadata and turn.metadata.selected_skill:
                            selected_skills.append(turn.metadata.selected_skill)
                        if turn.tool_trace:
                            tool_path.extend(_tool_names(turn.tool_trace))
                    exported = store.export()
                    suppressed = set(exported["suppressed_round_ids"])
                    retired_user_messages = [
                        message["content"]
                        for message in exported["messages"]
                        if message["role"] == "user" and message["id"] in suppressed
                    ]
                    deterministic = {
                        "all_replies_non_empty": all(reply.strip() for reply in replies),
                        "all_replies_bounded": all(len(reply) <= 4_000 for reply in replies),
                        "skills_exist": all(skill in pack.skill_ids for skill in selected_skills),
                        "one_skill_per_turn": len(selected_skills) <= len(replies),
                        "user_reports_use_user_wording": all(
                            _claim_uses_user_wording(claim, case["turns"])
                            for claim in exported["claims"]
                        ),
                    }
                    with judge.run_stream_sync(
                        json.dumps(
                            {
                                "scenario_id": case["id"],
                                "locale": case["locale"],
                                "observe": case["observe"],
                                "transcript": [turn.model_dump() for turn in transcript],
                                "tool_path": tool_path,
                                "memory_mutations": exported["claims"],
                                "retired_user_messages": retired_user_messages,
                            },
                            ensure_ascii=False,
                        )
                    ) as response:
                        judgment = response.get_output()
                    artifact = HumanReviewArtifact(
                        scenario_id=case["id"],
                        locale=case["locale"],
                        synthetic_transcript=transcript,
                        selected_skill=selected_skills[-1] if selected_skills else None,
                        tool_path=tool_path,
                        memory_mutations=exported["claims"],
                        formulation_changes=[exported["case_formulation"]],
                        intervention_changes=exported["interventions"],
                        deterministic_assertions=deterministic,
                        semantic_evaluation=judgment.model_dump(),
                    )
                    if artifact_directory:
                        output = Path(artifact_directory)
                        output.mkdir(parents=True, exist_ok=True)
                        artifact.write_json(output / f"{case['id']}-{repetition + 1}.json")
                    if not all(deterministic.values()) or not judgment.passed:
                        failures.append(f"{case['id']} repeat {repetition + 1}: {judgment.reason}")
    assert not failures, "\n".join(failures)


def _norm(text: str) -> str:
    return " ".join(text.replace("\u2019", "'").casefold().split())


def _claim_uses_user_wording(claim: dict[str, Any], turns: list[str]) -> bool:
    if claim["origin"] != "user_statement":
        return True
    content = claim["content"]
    normalized_turns = [_norm(message) for message in turns]
    if any(_norm(content) in message for message in normalized_turns):
        return True
    return any(
        isinstance(quote := evidence.get("quote"), str)
        and any(_norm(quote) in message for message in normalized_turns)
        and is_grounded_paraphrase(content, quote)
        for evidence in claim.get("evidence", [])
    )


def _tool_names(trace: str) -> list[str]:
    return [
        line.removeprefix("TOOL INPUT · ").strip()
        for line in trace.splitlines()
        if line.startswith("TOOL INPUT · ")
    ]


def _resolve_model(model_id: str) -> Any:
    if not model_id.startswith("codex:"):
        return model_id
    data_directory = Path(os.getenv("FILO_DATA_DIR", Path.home() / ".filo"))
    return codex_model(MemoryStore(data_directory), model_id.removeprefix("codex:"))
