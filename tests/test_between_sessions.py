"""Wave 5: help between sessions (experiment follow-up, recap, wellbeing check)."""

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic_ai import models
from pydantic_ai.models.function import DeltaToolCall, FunctionModel
from test_telegram_delivery import FakeBotApi, _channel, _update

from filo.chat import CASE_CONTEXT_PREAMBLE, ChatSession
from filo.cli import _chat_command, main
from filo.memory import (
    ClaimCorrection,
    ClaimFit,
    ClaimLifecycle,
    HypothesisReview,
    InterventionState,
    MemoryKind,
    MemoryMode,
    MemoryStore,
    RetentionPolicy,
    UserReport,
)
from filo.protocol import ProtocolPack
from filo.recap import build_recap, render_recap
from filo.wellbeing import (
    ITEMS_EN,
    ITEMS_IT,
    parse_answers,
    trend_lines,
    wellbeing_command,
    wellbeing_offer,
)

models.ALLOW_MODEL_REQUESTS = False
PACK = ProtocolPack.load(Path("protocols/transdiagnostic"))
T0 = datetime(2026, 10, 1, 9, 0, tzinfo=UTC)


def _experiment(
    store: MemoryStore,
    *,
    when: datetime = T0,
    state: InterventionState = InterventionState.AGREED,
    description: str = "Make one two-minute call",
):
    session = store.start_session(when)
    message_id = store.save_turn(session, "yes, I will try that", "Good.", [], when)
    return store.create_intervention(
        skill="take-a-small-step",
        description=description,
        state=state,
        linked_claim_ids=[],
        evidence_message_id=message_id,
        consent_quote="yes, I will try that",
        evidence_text="yes, I will try that",
        prediction="I think I will feel sick before it",
        planned_for="Monday before the team call",
        now=when,
    )


def _envelopes(store: MemoryStore, texts: list[str], now: datetime) -> list[dict[str, Any]]:
    """The case-data envelope the model received on each turn."""
    seen: list[dict[str, Any]] = []
    envelopes: list[dict[str, Any]] = []

    async def stream(messages: list[Any], _info: Any):
        for message in messages:
            for part in message.parts:
                content = str(getattr(part, "content", ""))
                if getattr(part, "part_kind", "") == "user-prompt" and content.startswith(
                    CASE_CONTEXT_PREAMBLE
                ):
                    seen.append(json.loads(content.removeprefix(CASE_CONTEXT_PREAMBLE)))
        yield "Thanks for telling me."

    session = ChatSession(FunctionModel(stream_function=stream), PACK, store, "en-US")
    for index, text in enumerate(texts):
        seen.clear()
        session.respond(text, now=now + timedelta(minutes=index))
        envelopes.append(seen[-1])
    return envelopes


def test_experiment_records_when_and_expected_outcome(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path)
    record = _experiment(store)
    store.update_intervention(
        record.id,
        state=InterventionState.AGREED,
        evidence_message_id=1,
        consent_quote="yes",
        evidence_text="yes, Tuesday instead",
        planned_for="Tuesday instead",
        now=T0 + timedelta(hours=1),
    )

    (stored,) = store.list_interventions()
    assert stored.prediction == "I think I will feel sick before it"
    assert stored.planned_for == "Tuesday instead"
    context = store.retrieve_case_context("unrelated words", follow_up_before=_later())
    assert context.active_interventions[0].planned_for == "Tuesday instead"


def _later() -> str:
    return (T0 + timedelta(days=3)).isoformat()


def test_first_turn_of_a_later_session_lists_the_experiment_to_follow_up(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path)
    record = _experiment(store)
    store.close_session(store.active_session(), end_reason=None, now=T0 + timedelta(hours=1))  # type: ignore[arg-type]

    first, second = _envelopes(store, ["Hi again", "Work was busy"], T0 + timedelta(days=3))

    assert first["follow_up_due"] == [record.id]
    assert first["active_interventions"][0]["planned_for"] == "Monday before the team call"
    assert second["follow_up_due"] == []
    assert "follow_up_due" in PACK.root_instructions


def test_reported_or_new_experiments_are_not_followed_up(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path)
    tried = _experiment(store)
    store.update_intervention(
        tried.id,
        state=InterventionState.TRIED,
        evidence_message_id=1,
        consent_quote="it went",
        evidence_text="it went fine",
        outcome="it went fine",
        now=T0 + timedelta(hours=1),
    )
    agreed_later = _experiment(store, when=T0 + timedelta(days=5), description="Send one email")

    context = store.retrieve_case_context("hello", follow_up_before=_later())

    assert context.follow_up_due == []
    assert agreed_later.id not in context.follow_up_due
    assert store.retrieve_case_context("hello").follow_up_due == []


def test_deleting_an_experiments_session_clears_when_it_was_planned(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path)
    _experiment(store)

    store.delete_session(store.active_session().id)  # type: ignore[union-attr]

    (record,) = store.list_interventions()
    assert record.state is InterventionState.STOPPED
    assert record.planned_for is None
    assert record.prediction is None


def _closed_session(store: MemoryStore, when: datetime, text: str, themes: list[str]) -> int:
    session = store.start_session(when)
    message_id = store.save_turn(session, text, "I hear you.", [], when)
    store.close_session(
        session, summary=f"Talked about {themes[0]}", themes=themes, now=when + timedelta(hours=1)
    )
    return message_id


def _recap_store(tmp_path: Path) -> tuple[MemoryStore, dict[str, str]]:
    store = MemoryStore(tmp_path)
    _closed_session(store, T0 - timedelta(days=40), "Old worries", ["work calls"])
    old_session = store.list_sessions()[-1].id
    _closed_session(store, T0, "Calls scare me", ["work calls", "sleep"])
    experiment = _experiment(store, when=T0 + timedelta(days=2))
    store.update_intervention(
        experiment.id,
        state=InterventionState.TRIED,
        evidence_message_id=1,
        consent_quote="I did it",
        evidence_text="I did it and it went ok",
        outcome="it went ok",
        now=T0 + timedelta(days=12),
    )
    store.close_session(store.active_session(), now=T0 + timedelta(days=2, hours=1))  # type: ignore[arg-type]
    message_id = _closed_session(
        store, T0 + timedelta(days=10), "I sleep six hours on weekdays", ["work calls"]
    )
    (report,) = store.add_user_reports(
        [
            UserReport(
                kind=MemoryKind.PATTERN,
                content="I sleep six hours on weekdays",
                evidence_quote="I sleep six hours on weekdays",
            )
        ],
        message_id,
        "I sleep six hours on weekdays",
        now=T0 + timedelta(days=10),
    )
    store.record_wellbeing_check([3, 3, 2, 2, 4], now=T0 + timedelta(days=15))
    return store, {"experiment": experiment.id, "report": report.id, "old_session": old_session}


def test_recap_draws_only_on_records_in_the_period(tmp_path: Path) -> None:
    store, ids = _recap_store(tmp_path)

    recap = build_recap(store, 4, now=T0 + timedelta(days=20))

    assert [item.theme for item in recap.recurring_themes] == ["work calls"]
    assert len(recap.recurring_themes[0].session_ids) == 2  # the 40-day-old session is outside
    assert [item.id for item in recap.experiments] == [ids["experiment"]]
    assert recap.experiments[0].outcome == "it went ok"
    assert [item.id for item in recap.new_reports] == [ids["report"]]
    assert recap.new_reports[0].evidence_message_ids
    assert [item.percentage for item in recap.wellbeing] == [56]
    rendered = render_recap(recap)
    assert ids["experiment"] in rendered and ids["report"] in rendered
    assert ids["old_session"] not in rendered
    assert ids["old_session"] not in recap.model_dump_json()


def test_an_empty_recap_says_so(tmp_path: Path) -> None:
    rendered = render_recap(build_recap(MemoryStore(tmp_path), 4))

    assert "Nothing recorded in this period yet." in rendered


def test_recap_command_is_read_only_and_outside_the_conversation(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    store, ids = _recap_store(tmp_path)
    session = ChatSession("test", PACK, store, "en-US")
    before = store.export()["messages"]

    assert _chat_command("/recap 52", session, store)

    assert ids["experiment"] in capsys.readouterr().out
    assert store.export()["messages"] == before


def test_the_model_can_ask_for_a_recap(tmp_path: Path) -> None:
    store, ids = _recap_store(tmp_path)
    returned: list[str] = []

    async def stream(messages: list[Any], _info: Any):
        returns = [
            part.content
            for message in messages
            for part in message.parts
            if getattr(part, "part_kind", "") == "tool-return"
        ]
        if returns:
            returned.append(json.dumps(returns[-1]))
            yield "Here is what changed."
            return
        yield {
            0: DeltaToolCall(
                name="retrieve_case_context",
                json_args=json.dumps({"query": "recap", "recap_weeks": 52}),
                tool_call_id="recap",
            )
        }

    turn = ChatSession(FunctionModel(stream_function=stream), PACK, store, "en-US").respond(
        "What changed over the last weeks?"
    )

    (payload,) = returned
    assert ids["experiment"] in payload and '"recap"' in payload
    assert '"wellbeing": []' in payload  # scores stay on the device
    assert turn.metadata is not None
    assert turn.metadata.referenced_intervention_ids == [ids["experiment"]]
    assert ids["report"] in turn.metadata.referenced_claim_ids


@pytest.mark.parametrize(
    ("argument", "expected"),
    [
        ("3 4 2 3 4", [3, 4, 2, 3, 4]),
        ("3,4,2,3,4", [3, 4, 2, 3, 4]),
        ("34234", [3, 4, 2, 3, 4]),
        ("3 4 2 3", None),
        ("3 4 2 3 6", None),
        ("3 4 2 3 4 1", None),
        ("a b c d e", None),
    ],
)
def test_wellbeing_answers_are_five_numbers_from_zero_to_five(
    argument: str, expected: list[int] | None
) -> None:
    assert parse_answers(argument) == expected


@pytest.mark.parametrize("locale", ["en-US", "it-IT"])
def test_wellbeing_check_is_recorded_encrypted_with_a_trend_and_no_labels(
    tmp_path: Path, locale: str
) -> None:
    store = MemoryStore(tmp_path)

    view = wellbeing_command(None, checks=store, settings=store, locale=locale)
    first = wellbeing_command("2 2 2 2 2", checks=store, settings=store, locale=locale, now=T0)
    second = wellbeing_command(
        "3 3 3 3 3", checks=store, settings=store, locale=locale, now=T0 + timedelta(days=14)
    )

    items = ITEMS_IT if locale == "it-IT" else ITEMS_EN
    assert all(item in view for item in items)
    assert "CC BY-NC-SA 3.0 IGO" in view
    assert "10/25" in first and "40" in first
    assert "60 (+20)" in second
    for text in (view, first, second):
        lowered = text.lower()
        for word in ("depress", "cutoff", "cut-off", "screening", "poor", "low well"):
            assert word not in lowered
    assert [check.raw_score for check in store.list_wellbeing_checks()] == [10, 15]
    assert b"answers" not in store.database_path.read_bytes()


def test_wellbeing_is_offered_unprompted_once_then_only_if_enabled(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path)

    def offer(day: int) -> str | None:
        return wellbeing_offer(
            checks=store, settings=store, locale="en-US", now=T0 + timedelta(days=day)
        )

    assert "I will not ask again" in (offer(0) or "")
    assert offer(1) is None
    assert offer(30) is None  # not enabled, so never again

    wellbeing_command("on", checks=store, settings=store, locale="en-US")
    assert offer(31) is not None
    assert offer(40) is None  # within two weeks of the last offer
    store.record_wellbeing_check([3, 3, 3, 3, 3], now=T0 + timedelta(days=44))
    assert offer(50) is None  # within two weeks of the last check
    assert offer(60) is not None

    wellbeing_command("off", checks=store, settings=store, locale="en-US")
    assert offer(90) is None


def test_wellbeing_checks_follow_the_memory_lifecycle(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    store = MemoryStore(tmp_path)
    old = store.record_wellbeing_check([1, 1, 1, 1, 1], now=T0 - timedelta(days=60))
    recent = store.record_wellbeing_check([4, 4, 4, 4, 4], now=T0)

    assert [item["raw_score"] for item in store.export()["wellbeing_checks"]] == [5, 20]

    assert main(["--data-dir", str(tmp_path), "memory", "wellbeing"]) == 0
    assert "80 (+60)" in capsys.readouterr().out

    removed = store.apply_retention(RetentionPolicy(raw_message_days=30), now=T0)
    assert removed["wellbeing_checks"] == 1
    assert [item.id for item in store.list_wellbeing_checks()] == [recent.id]
    assert not store.forget_wellbeing_check(old.id)

    assert main(["--data-dir", str(tmp_path), "memory", "forget", recent.id]) == 0
    assert store.list_wellbeing_checks() == []

    store.record_wellbeing_check([2, 2, 2, 2, 2])
    store.delete_all()
    assert store.list_wellbeing_checks() == []


def test_telegram_wellbeing_and_end_offer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    api = FakeBotApi(_update())
    monkeypatch.setattr("filo.telegram.urlopen", api)
    channel, store = _channel(tmp_path, [])

    def send(update_id: int, text: str) -> str:
        update = _update()
        update["update_id"] = update_id
        update["message"]["text"] = text
        channel.process_update(update)
        return api.delivered[-1][1]

    assert "I have felt calm and relaxed" in send(50, "/wellbeing")
    assert "Recorded: 15/25" in send(51, "/wellbeing 3 3 3 3 3")
    assert len(store.list_wellbeing_checks()) == 1
    send(52, "/end")
    assert "I will not ask again" in api.delivered[-1][1]
    send(53, "/end")
    assert "I will not ask again" not in api.delivered[-1][1]
    assert "WHO-5" in send(54, "/recap")


def test_transcript_only_mode_records_no_wellbeing_check(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path)
    session = ChatSession("test", PACK, store, "en-US", memory_mode=MemoryMode.TRANSCRIPT_ONLY)

    assert _chat_command("/wellbeing 3 3 3 3 3", session, store)

    assert store.list_wellbeing_checks() == []


def _hypothesis(store: MemoryStore, report_id: str, when: datetime) -> str:
    message_id = store.save_turn(
        store.active_session() or store.start_session(when),
        "yes, that fits me",
        "Noted.",
        [],
        when,
    )
    (report,) = [item for item in store.list_claims() if item.id == report_id]
    hypothesis = store.add_hypothesis(
        "Short sleep may make the calls feel harder",
        linked_claim_ids=[report_id],
        evidence_message_ids=[reference.message_id for reference in report.evidence],
        now=when,
    )
    store.review_hypotheses(
        [
            HypothesisReview(
                memory_id=hypothesis.id, fit=ClaimFit.FITS, evidence_quote="that fits me"
            )
        ],
        message_id,
        "yes, that fits me",
        now=when,
    )
    return hypothesis.id


def test_recap_never_brings_back_corrected_forgotten_or_archived_wording(tmp_path: Path) -> None:
    store, ids = _recap_store(tmp_path)
    when = T0 + timedelta(days=12)
    hypothesis_id = _hypothesis(store, ids["report"], when)
    message_id = store.save_turn(
        store.active_session(),  # type: ignore[arg-type]
        "that is wrong, I sleep fine",
        "Thanks for correcting me.",
        [],
        when,
    )
    store.correct_claim(
        ClaimCorrection(memory_id=ids["report"], correction_quote="that is wrong"),
        message_id,
        "that is wrong, I sleep fine",
        now=when,
    )
    store.forget_claim(hypothesis_id, now=when)

    recap = build_recap(store, 4, now=T0 + timedelta(days=20))
    payload = recap.model_dump_json() + render_recap(recap)

    assert "I sleep six hours on weekdays" not in payload
    assert "Short sleep may make the calls feel harder" not in payload
    assert hypothesis_id not in [item.id for item in recap.reviewed_hypotheses]
    (corrected,) = [item for item in recap.corrected if item.id == ids["report"]]
    assert corrected.content is None and corrected.evidence_message_ids == []
    assert f"{ids['report']}: no longer held" in render_recap(recap)
    assert [item.id for item in recap.new_reports] == []


def test_recap_drops_a_hypothesis_archived_by_retention(tmp_path: Path) -> None:
    store, ids = _recap_store(tmp_path)
    hypothesis_id = _hypothesis(store, ids["report"], T0 + timedelta(days=12))
    (hypothesis,) = [item for item in store.list_claims() if item.id == hypothesis_id]
    hypothesis.lifecycle = ClaimLifecycle.ARCHIVED  # what retention does to a stale hypothesis
    store._save_claim(hypothesis)

    recap = build_recap(store, 4, now=T0 + timedelta(days=20))

    assert recap.reviewed_hypotheses == []
    assert "Short sleep" not in render_recap(recap)


def test_the_model_recap_carries_no_wellbeing_scores(tmp_path: Path) -> None:
    store, _ids = _recap_store(tmp_path)

    recap = build_recap(store, 52, include_wellbeing=False)

    assert recap.wellbeing == []


def test_a_redelivered_telegram_wellbeing_update_records_one_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("filo.telegram.urlopen", FakeBotApi(_update()))
    channel, store = _channel(tmp_path, [])
    update = _update()
    update["message"]["text"] = "/wellbeing 3 3 3 3 3"
    queue = store.queue_telegram_output
    crashed = False

    def crash_once(*args: Any, **kwargs: Any) -> bool:
        nonlocal crashed
        if not crashed:
            crashed = True
            raise OSError("disk full")
        return queue(*args, **kwargs)

    monkeypatch.setattr(store, "queue_telegram_output", crash_once)

    with pytest.raises(OSError):
        channel.accept_update(update)  # the reply and offset failed, so the check rolled back
    assert store.list_wellbeing_checks() == []

    channel.process_update(update)  # Telegram hands the same update over again

    assert len(store.list_wellbeing_checks()) == 1
    assert store.load_app_state().telegram_update_offset == update["update_id"] + 1


@pytest.mark.parametrize("mode", [MemoryMode.EPHEMERAL, MemoryMode.TRANSCRIPT_ONLY])
def test_modes_that_keep_no_checks_never_offer_one(tmp_path: Path, mode: MemoryMode) -> None:
    disk = MemoryStore(tmp_path)
    memory = MemoryStore(ephemeral=True) if mode is MemoryMode.EPHEMERAL else disk
    session = ChatSession("test", PACK, memory, "en-US", memory_mode=mode)
    outputs: list[str] = []

    assert _chat_command("/end", session, disk, output=outputs.append)

    assert not any("WHO-5" in text for text in outputs)
    state = disk.load_app_state()
    assert not state.wellbeing_invited and state.wellbeing_offered_at is None


def test_delete_before_removes_older_wellbeing_checks(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path)
    store.record_wellbeing_check([1, 1, 1, 1, 1], now=T0 - timedelta(days=10))
    recent = store.record_wellbeing_check([4, 4, 4, 4, 4], now=T0 + timedelta(days=10))

    assert store.delete_before(T0)["wellbeing_checks"] == 1

    assert [item.id for item in store.list_wellbeing_checks()] == [recent.id]


def test_if_then_plan_flows_through_context_recap_and_cleanup(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path)
    session = store.start_session(T0)
    mid = store.save_turn(session, "yes, I will try the two-minute call", "Great.", [], T0)
    record = store.create_intervention(
        skill="take-a-small-step",
        description="Make one two-minute call",
        state=InterventionState.AGREED,
        linked_claim_ids=[],
        evidence_message_id=mid,
        consent_quote="yes, I will try",
        evidence_text="yes, I will try the two-minute call",
        planned_for="Monday morning",
        if_then_plan="If I hesitate at 9am, I will send a quick text first",
        now=T0,
    )
    updated = store.update_intervention(
        record.id,
        state=InterventionState.AGREED,
        evidence_message_id=mid,
        consent_quote="yes",
        evidence_text="yes, Tuesday instead",
        if_then_plan="If I freeze before dialing, I will take three breaths and dial",
        now=T0 + timedelta(hours=1),
    )
    assert updated.if_then_plan == "If I freeze before dialing, I will take three breaths and dial"

    context = store.retrieve_case_context("dialing", follow_up_before=_later())
    assert context.active_interventions[0].if_then_plan == updated.if_then_plan

    recap = build_recap(store, 4, now=T0 + timedelta(days=2))
    assert recap.experiments[0].if_then_plan == updated.if_then_plan
    rendered = render_recap(recap)
    assert "if-then plan: If I freeze before dialing" in rendered

    # Deleting the backing session clears if_then_plan cleanly too.
    store.delete_session(session.id)
    (wiped,) = store.list_interventions()
    assert wiped.if_then_plan is None


def test_meaningful_changes_flow_to_context_recap_and_clear_on_forget(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path)
    s1 = store.start_session(T0)
    store.save_turn(s1, "I avoided the boat trip on Saturday", "What held you back?", [], T0)
    store.close_session(
        s1,
        summary="Talked about avoiding the boat trip.",
        themes=["avoidance"],
        meaningful_changes=["Spoke up to my manager instead of going silent"],
        now=T0 + timedelta(hours=1),
    )

    context = store.retrieve_case_context("hello", now=T0 + timedelta(days=2))
    assert context.latest_session is not None
    assert context.latest_session.meaningful_changes == [
        "Spoke up to my manager instead of going silent"
    ]

    recap = build_recap(store, 4, now=T0 + timedelta(days=2))
    assert recap.sessions[0].meaningful_changes == [
        "Spoke up to my manager instead of going silent"
    ]
    rendered = render_recap(recap)
    assert "What shifted" in rendered
    assert "Spoke up to my manager instead of going silent" in rendered

    # Forgetting content from that session clears its reflection including meaningful_changes.
    s2 = store.start_session(T0 + timedelta(days=3))
    req = "Please forget the boat trip"
    req_id = store.save_turn(s2, req, "Done.", [], T0 + timedelta(days=3))
    store.forget_content(["avoided the boat trip"], "Please forget", req_id, req)
    after = build_recap(store, 4, now=T0 + timedelta(days=4))
    assert all(not item.meaningful_changes for item in after.sessions)
    assert "What shifted" not in render_recap(after)


def test_unreviewed_prior_agreed_experiment_stays_pinned_on_turn_2_plus(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path)
    record = _experiment(store, when=T0)
    store.close_session(store.active_session(), end_reason=None, now=T0 + timedelta(hours=1))  # type: ignore[arg-type]

    first, second = _envelopes(
        store, ["Hi again", "The weather outside was rainy today"], T0 + timedelta(days=3)
    )
    assert first["follow_up_due"] == [record.id]
    assert any(item["id"] == record.id for item in first["active_interventions"])
    # Turn 2+: follow_up_due stays Turn-1-only, while the unreviewed prior AGREED experiment
    # remains pinned in active_interventions even on an unrelated message.
    assert second["follow_up_due"] == []
    assert any(item["id"] == record.id for item in second["active_interventions"])


def test_wellbeing_trend_lines_show_compact_item_shifts_en_and_it(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path)
    store.record_wellbeing_check([2, 4, 2, 1, 3], now=T0)
    store.record_wellbeing_check([2, 2, 2, 3, 3], now=T0 + timedelta(days=14))
    checks = store.list_wellbeing_checks()

    en_output = "\n".join(trend_lines(checks, "en-US"))
    it_output = "\n".join(trend_lines(checks, "it-IT"))
    assert "rested +2" in en_output and "calm -2" in en_output
    assert "riposo +2" in it_output and "calma -2" in it_output
    assert "mood" not in en_output and "umore" not in it_output  # unchanged items omitted
    for text in (en_output, it_output):
        lowered = text.lower()
        for word in ("depress", "cutoff", "cut-off", "screening", "poor", "low well"):
            assert word not in lowered

    # Small shifts (<2) emit no item-shift line.
    small_store = MemoryStore(tmp_path / "small")
    small_store.record_wellbeing_check([2, 2, 2, 2, 2], now=T0)
    small_store.record_wellbeing_check([3, 3, 2, 1, 2], now=T0 + timedelta(days=14))
    assert "Item shifts" not in "\n".join(trend_lines(small_store.list_wellbeing_checks(), "en-US"))

    # Strictly off-model: model recap excludes wellbeing completely.
    assert (
        build_recap(store, 52, include_wellbeing=False, now=T0 + timedelta(days=20)).wellbeing == []
    )


def test_build_recap_filters_forgotten_terms_and_semantic_anchors(tmp_path: Path) -> None:
    class SynonymEmbedder:
        def _vec(self, text: str) -> list[float]:
            folded = text.casefold()
            if any(word in folded for word in ("gravidanza", "incinta", "maternita")):
                return [1.0, 0.0, 0.0]
            return [0.0, 1.0, 0.0]

        def embed_documents_sync(self, docs: list[str]) -> SimpleNamespace:
            return SimpleNamespace(embeddings=[self._vec(doc) for doc in docs])

        def embed_query_sync(self, query: str) -> SimpleNamespace:
            return SimpleNamespace(embeddings=[self._vec(query)])

    store = MemoryStore(tmp_path, embedding_model="test:synonym", embedder=SynonymEmbedder())

    s1 = store.start_session(T0)
    m1 = store.save_turn(s1, "Mia sorella e incinta e sono agitata", "Capisco.", [], T0)
    store.add_user_reports(
        [
            UserReport(
                kind=MemoryKind.PATTERN,
                content="Mia sorella e incinta e sono agitata",
                evidence_quote="Mia sorella e incinta e sono agitata",
            )
        ],
        m1,
        "Mia sorella e incinta e sono agitata",
        now=T0,
    )
    store.create_intervention(
        skill="take-a-small-step",
        description="Scrivere una nota su come reagire alla notizia che e incinta",
        state=InterventionState.AGREED,
        linked_claim_ids=[],
        evidence_message_id=m1,
        now=T0,
    )
    store.close_session(
        s1,
        summary="Notizia della sorella incinta.",
        themes=["sorella incinta"],
        now=T0 + timedelta(hours=1),
    )

    s2 = store.start_session(T0 + timedelta(days=2))
    m2 = store.save_turn(s2, "Ho curato il giardino domenica", "Bello.", [], T0 + timedelta(days=2))
    store.add_user_reports(
        [
            UserReport(
                kind=MemoryKind.PATTERN,
                content="Ho curato il giardino domenica",
                evidence_quote="Ho curato il giardino domenica",
            )
        ],
        m2,
        "Ho curato il giardino domenica",
        now=T0 + timedelta(days=2),
    )
    store.close_session(
        s2,
        summary="Giardinaggio domenicale.",
        themes=["sorella incinta", "giardino"],
        now=T0 + timedelta(days=2, hours=1),
    )

    # Forget using synonym term "gravidanza" (0 lexical overlap with "incinta", cosine 1.0).
    s3 = store.start_session(T0 + timedelta(days=5))
    req = "Per favore dimentica tutto sulla gravidanza"
    req_id = store.save_turn(s3, req, "Fatto.", [], T0 + timedelta(days=5))
    store.forget_content([], "Per favore dimentica", req_id, req, topic_terms=["gravidanza"])

    recap = build_recap(store, 4, now=T0 + timedelta(days=6))
    dumped = recap.model_dump_json().casefold()
    assert "incinta" not in dumped
    assert "gravidanza" not in dumped
    assert all(item.id != s1.id for item in recap.sessions)
    assert recap.experiments == []
    assert all("incinta" not in (item.content or "") for item in recap.new_reports)
    assert all("incinta" not in item.theme for item in recap.recurring_themes)
    assert "giardino" in dumped

    # Voluntary revisit AFTER the forget cutoff appears cleanly in recap.
    s4 = store.start_session(T0 + timedelta(days=8))
    m4 = store.save_turn(
        s4,
        "Oggi voglio riparlare della gravidanza di mia sorella",
        "Va bene.",
        [],
        T0 + timedelta(days=8),
    )
    store.add_user_reports(
        [
            UserReport(
                kind=MemoryKind.PATTERN,
                content="Voglio riparlare della gravidanza di mia sorella",
                evidence_quote="Oggi voglio riparlare della gravidanza di mia sorella",
            )
        ],
        m4,
        "Oggi voglio riparlare della gravidanza di mia sorella",
        now=T0 + timedelta(days=8),
    )
    store.close_session(
        s4,
        summary="Ha scelto di riparlare della gravidanza.",
        themes=["gravidanza"],
        now=T0 + timedelta(days=8, hours=1),
    )
    revisited = build_recap(store, 4, now=T0 + timedelta(days=9))
    assert any(item.id == s4.id for item in revisited.sessions)
    assert any("gravidanza" in (item.content or "").casefold() for item in revisited.new_reports)
