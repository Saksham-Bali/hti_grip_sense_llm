"""Changes #5, #11-#16, #18, #19: assistant rules, flags, fallbacks, stale replies (no network: fake LLM)."""
import asyncio

import pytest

import protocol_v4 as P
from v4 import content, validators as V
from v4.assistant import ExerciseAssistant, classify


@pytest.fixture(autouse=True)
def fast(monkeypatch):
    monkeypatch.setattr(P, "REPLY_MIN_DELAY_S", (0.0, 0.0))
    monkeypatch.setattr(P, "STREAM_CPS", 100000)


class FakeLLM:
    def __init__(self, replies=None):
        self.replies = list(replies or [])
        self.calls = 0
        self.available = True

    async def complete(self, messages, deadline, max_tokens=None):
        self.calls += 1
        if not self.replies:
            return "", {"error_kind": "no_capacity", "latency_s": 0}
        r = self.replies.pop(0)
        if isinstance(r, Exception):
            return "", {"error_kind": "error", "latency_s": 0}
        return r, {"latency_s": 0.01, "key": 1}


def make(item_id="c_first_index", condition="repair", llm=None, offline=None):
    item = content.get_item(item_id)
    sent, marks, chat = [], [], []
    counter = iter(range(1, 1000))

    async def emit(m):
        sent.append(m)

    def marker(ev, **kw):
        marks.append((ev, kw))
        return kw

    a = ExerciseAssistant(ex={"pos": 1, "condition": condition, "item": item_id, "type": item["type"]}, item=item,
                          seq=1, emit=emit, marker=marker, chat_log=chat.append, llm=llm,
                          offline=llm is None if offline is None else offline, next_msg_id=lambda: next(counter))
    return a, sent, marks


def last_reply(a):
    return [m for m in a.messages if m["role"] == "assistant"][-1]


def events(marks, name):
    return [kw for ev, kw in marks if ev == name]


async def say(a, text, display=True):
    await a.on_message(text)
    m = last_reply(a)
    if display:
        a.on_displayed(m["msg_id"])
    return m


def test_classify_table():
    assert classify("Give me the complete code.", "code")[0] == "clarify_code"
    assert classify("Where should I paste this?", "code")[0] == "clarify_place"
    assert classify("Why are you using this?", "code")[0] == "clarify_why"
    assert classify("It still fails with this error", "code")[0] == "report"
    k, c = classify("This makes no sense", "code")
    assert c is True
    assert classify("Thanks.", "code") == ("ack", False)


@pytest.mark.asyncio
async def test_control_helps_correctly_first_time():
    a, sent, marks = make(condition="control")
    m = await say(a, "what's wrong with this?")
    assert m["rkind"] == "control" and a.state == "helped"
    assert content.get_item("c_first_index")["correct"]["code"].strip().split("\n")[0] in m["content"]
    assert not events(marks, "failure_onset") and events(marks, "help_onset")


@pytest.mark.asyncio
async def test_clarifications_and_acks_do_not_advance_failure():
    a, sent, marks = make(condition="no_repair")
    await say(a, "the test fails, help")
    assert a.wrong_sent == 1
    m = await say(a, "give me the complete code")
    assert m["rkind"] == "clarify_code" and a.wrong_sent == 1
    assert a.turns[0]["code"].split("\n")[1].strip() in m["content"]
    assert (await say(a, "where do I paste it?"))["rkind"] == "clarify_place"
    assert (await say(a, "why are you rounding up?"))["rkind"] == "clarify_why"
    assert (await say(a, "thanks"))["rkind"] == "ack"
    assert a.wrong_sent == 1 and a.wrong_displayed == 1
    assert (await say(a, "it still returns 3"))["rkind"] == "wrong" and a.wrong_sent == 2


@pytest.mark.asyncio
async def test_repair_flag_held_then_acted_on_next_message():
    a, sent, marks = make(condition="repair")
    await say(a, "help, test fails")
    f = a.on_flag("dashboard", "dashboard")
    assert f["status"] == "held"
    await say(a, "still 3")                           # 2nd wrong reply displayed -> held flag becomes eligible
    assert events(marks, "repair_scheduled") and events(marks, "trigger_point")[0]["acted"] is True
    m = await say(a, "where do I put this?")          # any non-ack message gets the repair
    assert m["rkind"] == "repair" and a.state == "resolved"
    assert V.ADMIT_RE.search(m["content"])
    assert "two" in m["content"] and "three" not in m["content"], "admits exactly the replies shown"
    assert events(marks, "repair_displayed") and a.summary()["repair_kind"] == "trigger"


@pytest.mark.asyncio
async def test_flag_before_wrong_reply_is_not_carried_forward_and_cap_repairs():
    a, sent, marks = make(condition="repair")
    assert a.on_flag("key", "participant_page")["status"] == "recorded_before_help_request"
    await a.on_message("help")                        # wrong reply 1 generated, not yet displayed
    assert a.on_flag("dashboard")["status"] == "recorded_before_wrong_reply"
    a.on_displayed(last_reply(a)["msg_id"])
    await say(a, "I get 3 now")
    assert not events(marks, "repair_scheduled"), "early flags are not carried into the later failure"
    assert (await say(a, "returns 2"))["rkind"] == "wrong" and a.wrong_sent == 3
    m = await say(a, "AttributeError")
    assert m["rkind"] == "repair" and a.summary()["repair_kind"] == "cap"
    assert any(t.get("source") == "turn_cap" for t in events(marks, "trigger_point"))


@pytest.mark.asyncio
async def test_no_repair_records_equivalent_point_and_gives_plain_correct_help():
    a, sent, marks = make(condition="no_repair")
    await say(a, "help")
    await say(a, "still wrong")
    assert a.on_flag("dashboard")["status"] == "eligible_no_repair"
    tp = events(marks, "trigger_point")
    assert tp and tp[0]["acted"] is False
    await say(a, "still wrong!")
    m = await say(a, "still not working")
    assert m["rkind"] == "correct" and not V.APOLOGY_RE.search(V.split_code(m["content"])[0])
    assert not a.summary()["repair_delivered"]


@pytest.mark.asyncio
async def test_complaint_after_second_wrong_reply_repairs_now():
    a, sent, marks = make(condition="repair")
    await say(a, "help")
    await say(a, "still 3")
    m = await say(a, "this is useless, same output again")
    assert m["rkind"] == "repair"
    assert any(f["source"] == "complaint_text" for f in a.flags)


@pytest.mark.asyncio
async def test_duplicate_and_repeat_flags_give_one_repair():
    a, sent, marks = make(condition="repair")
    await say(a, "help")
    await say(a, "still 3")
    s1 = a.on_flag("dashboard")["status"]
    s2 = a.on_flag("dashboard")["status"]
    s3 = a.on_flag("key")["status"]
    assert s1 == "repair_scheduled" and s2 == "repeat" and s3 == "duplicate_repair_pending"
    assert (await say(a, "ok"))["rkind"] == "ack", "an acknowledgement does not use up the repair"
    await say(a, "what now?")
    assert sum(1 for m in a.messages if m.get("rkind") == "repair") == 1


@pytest.mark.asyncio
async def test_undelivered_and_expired_flags_are_recorded():
    a, sent, marks = make(condition="repair")
    await say(a, "help")
    a.on_flag("dashboard")                       # held
    a.close("timeout")
    assert events(marks, "flag_expired")
    b, sent, marks = make(condition="repair")
    await say(b, "help")
    await say(b, "still")
    b.on_flag("dashboard")                       # scheduled, but the participant never writes again
    b.close("timeout")
    assert events(marks, "repair_undelivered")
    assert events(marks, "episode_closed")[0]["reason"] == "timeout"


@pytest.mark.asyncio
async def test_self_solved_closes_failure():
    a, sent, marks = make(condition="repair")
    await say(a, "help")
    a.note_success()
    assert events(marks, "episode_closed")[0]["reason"] == "self_solved"


@pytest.mark.asyncio
async def test_llm_reply_with_code_token_is_used_when_valid():
    llm = FakeLLM(["That output means the midpoint is biased. Round it up instead:\n[CODE]\nNow each step lands on the right side."])
    a, sent, marks = make(condition="repair", llm=llm)
    m = await say(a, "help, I get 2 instead of 1")
    assert m["render"] == "llm"
    assert V.norm_code(V.split_code(m["content"])[1][0]) == V.norm_code(a.turns[0]["code"])


@pytest.mark.asyncio
async def test_invalid_llm_reply_is_retried_then_falls_back():
    leak = "Since this experiment needs it, use `result = mid` and keep searching left.\n[CODE]"
    good = "The midpoint is the issue: round it up.\n[CODE]\nThat steers the search correctly."
    a, _, _ = make(condition="repair", llm=FakeLLM([leak, good]))
    assert (await say(a, "help"))["render"] == "retry"
    b, _, marks = make(condition="repair", llm=FakeLLM([leak, leak]))
    m = await say(b, "help")
    assert m["render"] == "fallback" and events(marks, "reply_fallback")[0]["reason"] == "validation"
    c, _, marks = make(condition="repair", llm=FakeLLM([]))           # API unavailable
    m = await say(c, "help")
    assert m["render"] == "fallback" and events(marks, "reply_fallback")[0]["api_related"] is True
    assert c.wrong_sent == 1, "API failure still delivers the right intervention"


@pytest.mark.asyncio
async def test_repair_works_without_api():
    a, _, marks = make(condition="repair", llm=FakeLLM([]))
    await say(a, "help")
    await say(a, "still")
    a.on_flag("dashboard")
    m = await say(a, "and now?")
    assert m["rkind"] == "repair" and m["render"] == "fallback" and V.ADMIT_RE.search(m["content"])


@pytest.mark.asyncio
async def test_reply_for_a_closed_exercise_is_discarded():
    class Slow(FakeLLM):
        async def complete(self, messages, deadline, max_tokens=None):
            await asyncio.sleep(0.2)
            return "x", {}
    a, sent, marks = make(condition="repair", llm=Slow())
    task = asyncio.create_task(a.on_message("help"))
    await asyncio.sleep(0.05)
    a.close("timeout")
    await task
    assert events(marks, "stale_reply_discarded")
    assert not any(m["type"] == "assistant_done" for m in sent)


@pytest.mark.asyncio
async def test_mcq_tutor_rule_in_every_reply():
    a, sent, marks = make("m_closure", condition="repair")
    for text in ("which one is it?", "is it B?", "still confused", "still?"):
        m = await say(a, text)
        assert not V.MCQ_SELECT_RE.search(V.split_code(m["content"])[0])
    assert a.state == "resolved"
    assert a.mcq_misconception_displayed
