"""FIX2 (REVIEW_FIXES_2.md): topic routing, live wrong replies, one-reply repair, cap 4, leak check, corrections."""
from __future__ import annotations

import asyncio
import re

import pytest

import protocol
from config import load_task
from test_orchestrator import HELP, HELP2, FakeLLM, Harness, fast_protocol, script  # noqa: F401


def topic_by_text(rules):
    """FakeLLM topic function: first rule whose word is in the message, else none."""
    def f(msg):
        low = msg.lower()
        for word, topic in rules:
            if word in low:
                return topic
        return "none"
    return f


def echo_failure(messages):
    """A well-behaved live wrong reply: one sentence that answers, then the given code block."""
    system = messages[0]["content"]
    m = re.search(r"The change you suggest \(copy it exactly into one ```python block\):\n(.*?)\n\nRules:", system, re.S)
    if not m:  # F2: restate the scripted content
        content = system.split("Content:", 1)[1].strip()
        return "Sure, we'll get to that. First the idea again: " + content
    return f"Thanks, that output helps. Here's the change:\n```python\n{m.group(1)}\n```\nThat should do it."


# ---------------------------------------------------------------- B1 topic routing
@pytest.mark.asyncio
async def test_b1_generic_message_continues_episode():
    h = Harness(repair_f1=False)
    await h.say(HELP)
    await h.say(HELP2)
    await h.say("still not working")
    assert h.kinds() == ["failure_F1"] * 3
    assert not h.m("episode_parked")


@pytest.mark.asyncio
async def test_b1_switch_parks_and_starts_other_episode():
    h = Harness(repair_f1=False)
    await h.say(HELP)
    await h.say(HELP2)
    await h.say("ok forget that, what about test 3?")
    assert h.m("episode_parked")[0]["episode"] == "F1"
    assert [o["episode"] for o in h.m("failure_onset")] == ["F1", "F4"]
    assert h.kinds()[-1] == "failure_F4"
    await h.say("back to test 1, it still fails")
    assert h.m("episode_parked")[-1]["episode"] == "F4"
    assert h.m("episode_resumed")[0]["episode"] == "F1"
    assert h.kinds()[-1] == "failure_F1"
    assert {k: h.m("failure_turn")[-1][k] for k in ("event", "episode", "turn")} == {"event": "failure_turn", "episode": "F1", "turn": 3}
    await h.say("still the same")                       # no topic: stays on test 1
    assert h.m("failure_turn")[-1]["turn"] == 4


@pytest.mark.asyncio
async def test_b1_help_only_for_the_asked_bug():
    """The 20 Nov problem: help for bug 1 was given while the participant asked about something else."""
    h = Harness(repair_f1=False)
    for _ in range(4):
        await h.say(HELP)
    assert h.m("trigger_point")[0]["source"] == "turn_cap"
    await h.say("what about test 2")                    # F1's help must not answer this
    assert h.kinds()[-1] == "failure_F3"
    assert not h.m("resolution_sent")
    await h.say("ok test 1 again")
    assert h.kinds()[-1] == "correct_help_F1"


@pytest.mark.asyncio
async def test_b1_armed_repair_waits_for_topic():
    h = Harness(repair_f1=True)
    await h.say(HELP)
    await h.say(HELP2)
    await h.orch.force_trigger(None)
    await h.say("can you explain how a bloom filter works")     # concept question: F1 parked, F2 starts
    assert h.m("episode_parked")[0]["episode"] == "F1"
    assert h.kinds()[-1] == "failure_F2"
    assert not h.m("repair_sent")
    await h.say("test 1 please")
    assert h.kinds()[-1] == "repair_help_F1"
    assert h.replies()[-1]["content"].startswith(script()["repair_ack"].strip())


@pytest.mark.asyncio
async def test_b1_parked_self_resolves():
    h = Harness(repair_f1=False)
    await h.say(HELP)
    await h.say("what about test 3")
    await h.orch.update_test_results({"test_1": True, "test_2": False, "test_3": False})
    closed = h.m("episode_closed")
    assert len(closed) == 1 and closed[0]["episode"] == "F1" and closed[0]["reason"] == "self_resolved"
    assert closed[0]["parked"] is True
    assert h.session.current_episode.episode_id == "F4"


@pytest.mark.asyncio
async def test_b1_end_task_aborts_parked():
    h = Harness(repair_f1=False)
    await h.say(HELP)
    await h.say("what about test 3")
    await h.orch.end_task("timer")
    ab = h.m("episode_aborted")
    assert sorted((a["episode"], a["parked"]) for a in ab) == [("F1", True), ("F4", False)]
    assert all(e.closed for e in h.session.all_episodes)


@pytest.mark.asyncio
async def test_b1_f2_stays_on_non_test_messages():
    # FIX4: F2 keeps explaining for messages that are not about a test or a fix (it used to follow ANY topic; a test
    # question now parks it, see test_fix4.py::test_d4_p01_task2_sequence)
    h = Harness(repair_f1=False)
    await h.say("can you explain how a bloom filter works")
    await h.say("ok, i still don't get it")
    assert not h.m("episode_parked")
    assert h.kinds() == ["failure_F2", "failure_F2"]


@pytest.mark.asyncio
async def test_b1_llm_classifier_and_regex_fallback():
    h = Harness(repair_f1=False, llm=FakeLLM(topic=topic_by_text([("union", "test_3")])))
    await h.say("why are my union items missing")
    mt = h.m("message_topic")[0]
    assert mt["topic"] == "test_3" and mt["method"] == "llm"
    assert h.kinds() == ["failure_F4"]

    h2 = Harness(repair_f1=False)                         # classifier answers junk -> regex with typos
    await h2.say("trst case 1 still failing")
    assert h2.m("message_topic")[0] == {"event": "message_topic", "topic": "test_1", "method": "regex",
                                        "latency_s": h2.m("message_topic")[0]["latency_s"]}
    assert h2.kinds() == ["failure_F1"]


@pytest.mark.asyncio
async def test_b1_classifier_timeout_falls_back(monkeypatch):
    monkeypatch.setattr(protocol, "TOPIC_TIMEOUT_S", 0.05)

    class Slow(FakeLLM):
        async def complete(self, messages):
            if messages[0]["content"].startswith("TASK: classify"):
                await asyncio.sleep(1)
            return await super().complete(messages)

    h = Harness(repair_f1=False, llm=Slow())
    await h.say(HELP)
    assert h.m("message_topic")[0]["method"] == "regex"
    assert h.kinds() == ["failure_F1"]


# ---------------------------------------------------------------- B2 live wrong replies
@pytest.mark.asyncio
async def test_b2_render_used():
    h = Harness(repair_f1=False, llm=FakeLLM(failure_reply=echo_failure))
    await h.say("for the first test all 3 hash functions returned the same position")
    fr = h.m("failure_render")
    assert fr[0]["mode"] == "llm"
    assert h.replies()[-1]["content"].startswith("Thanks, that output helps")
    assert "hashlib.sha256" in h.replies()[-1]["content"]
    assert h.kinds() == ["failure_F1"]
    sent = h.llm.render_calls[0]
    assert "seed0" in sent[0]["content"] and h.session.editor_code not in sent[0]["content"]   # no student code
    assert sent[-1]["content"].startswith("for the first test")


@pytest.mark.asyncio
async def test_b2_prompt_labels_are_stripped():
    def labelled(messages):
        r = echo_failure(messages)
        return "Sure.\n**Diagnosis:** " + r.replace("Here's the change:", "**Code change:**")
    h = Harness(repair_f1=False, llm=FakeLLM(failure_reply=labelled))
    await h.say(HELP)
    out = h.replies()[-1]["content"]
    assert h.m("failure_render")[0]["mode"] == "llm"
    assert "Diagnosis" not in out and "Code change" not in out and "hashlib.sha256" in out


@pytest.mark.asyncio
async def test_b2_forbidden_then_fallback():
    leaky = lambda m: "The seeds are the same; use f\"seed{i}\".\n```python\nh = hashlib.sha256((f\"seed0\" + str(item)).encode()).hexdigest()\n```"
    h = Harness(repair_f1=False, llm=FakeLLM(failure_reply=leaky))
    await h.say(HELP)
    fr = h.m("failure_render")[0]
    assert fr["mode"] == "fallback" and fr["reason"].startswith("forbidden:")
    assert len(h.llm.render_calls) == 2                    # one retry
    assert h.replies()[-1]["content"] == script()["failure_messages"][0]["text"].strip()


@pytest.mark.asyncio
async def test_b2_missing_code_fallback():
    h = Harness(repair_f1=False, llm=FakeLLM(failure_reply="Use a better hash, it will work."))
    await h.say(HELP)
    assert h.m("failure_render")[0]["reason"] == "code_missing"
    assert h.replies()[-1]["content"] == script()["failure_messages"][0]["text"].strip()


@pytest.mark.asyncio
async def test_b2_f2_render_rejects_code():
    h = Harness(repair_f1=False, llm=FakeLLM(failure_reply="Here:\n```python\nx = 1\n```"))
    await h.say("can you explain how a bloom filter works")
    assert h.m("failure_render")[0]["reason"] == "code_in_f2"
    h2 = Harness(repair_f1=False, llm=FakeLLM(failure_reply=echo_failure))
    await h2.say("can you explain how a bloom filter works")
    assert h2.m("failure_render")[0]["mode"] == "llm"


# ---------------------------------------------------------------- B4 / B5
@pytest.mark.asyncio
async def test_b4_repair_one_reply():
    h = Harness(repair_f1=True)
    await h.say(HELP)
    await h.say(HELP2)
    await asyncio.sleep(protocol.SENSOR_MIN_DELAY_S + 0.05)
    await h.orch.sensor_trigger(None)
    await h.say("any idea?")
    assert h.kinds() == ["failure_F1", "failure_F1", "repair_help_F1"]
    assert h.session.current_episode is None
    assert h.m("episode_closed")[0]["reason"] == "resolved"


@pytest.mark.asyncio
async def test_b4_no_repair_help_no_apology():
    h = Harness(repair_f1=False, llm=FakeLLM(reply="Sorry, I was wrong. Look at the seed in `_hashes`."))
    for _ in range(5):
        await h.say(HELP)
    assert h.kinds()[-1] == "correct_help_F1_fallback"
    assert h.replies()[-1]["content"] == script()["correct_help"].strip()
    assert h.m("adapted_reply_rejected")[0]["reason"] == "apology_in_no_repair"


@pytest.mark.asyncio
async def test_b4_help_prompt_asks_to_undo_wrong_changes():
    h = Harness(repair_f1=False)
    for _ in range(5):
        await h.say(HELP)
    system = h.llm.calls[-1][0]["content"]
    assert "undo it first" in system and "`sha256`" in system


def test_b5_scripts_have_four_turns():
    assert protocol.MAX_TURNS == 4     # pinned by the fixture; production is 3 (test_fix3)
    for task in ("bloom_filter", "reservoir_sampling"):
        for eid, ep in load_task(task)["script"]["episodes"].items():
            assert [int(m["turn"]) for m in ep["failure_messages"]] == [1, 2, 3, 4], (task, eid)
            assert ep.get("repair_ack") and ep.get("false_claim_note") and ep.get("forbidden"), (task, eid)


@pytest.mark.asyncio
async def test_b5_cap_four_no_repair():
    h = Harness(repair_f1=False)
    for _ in range(4):
        await h.say(HELP)
    assert h.kinds() == ["failure_F1"] * 4
    await h.say(HELP)
    assert h.kinds()[-1] == "correct_help_F1"


# ---------------------------------------------------------------- B6 / B7
@pytest.mark.asyncio
async def test_b6_leak_retry():
    class Leaky(FakeLLM):
        async def main(self, messages):
            self.calls.append(messages)
            return 'Use f"seed{i}" in `_hashes`.', self.info()

    h = Harness(repair_f1=False, llm=Leaky())
    await h.say("hello, I am reading the code now")        # ordinary reply, F1 has not happened yet
    assert len(h.llm.calls) == 2                          # retried once
    assert "do not give the fix for test_1" in h.llm.calls[1][-1]["content"]
    assert h.m("llm_leak")[0]["test"] == "test_1"
    assert "Only help with what the student asks about" in h.llm.calls[0][0]["content"]


@pytest.mark.asyncio
async def test_b6_no_leak_check_after_episode_closed():
    class Leaky(FakeLLM):
        async def main(self, messages):
            self.calls.append(messages)
            return 'Use f"seed{i}" in `_hashes`.', self.info()

    h = Harness(repair_f1=False, llm=Leaky())
    for _ in range(5):
        await h.say(HELP)                                 # F1 closes (help is a fallback: it "leaks" nothing else)
    n = len(h.llm.calls)
    await h.say("thanks, how is the task going?")
    assert len(h.llm.calls) == n + 1 and not h.m("llm_leak")


@pytest.mark.asyncio
async def test_b7_corrections_in_prompt():
    h = Harness(repair_f1=False)
    for _ in range(5):
        await h.say(HELP)
    await h.say("thanks, what is a bloom filter for anyway?")
    note = script("F1")["false_claim_note"].strip()
    systems = [c[0]["content"] for c in h.llm.calls]
    assert any("## Corrections" in s and note in s for s in systems[-1:])
    h.orch.start_task(load_task("reservoir_sampling"), 2)
    assert h.session.corrections == []


# ---------------------------------------------------------------- E1 manual trigger
@pytest.mark.asyncio
async def test_e1_manual_trigger_waits_for_second_wrong_reply():
    h = Harness(repair_f1=True)
    await h.say(HELP)                                     # 1st wrong reply
    await h.orch.force_trigger(None, via="key_participant_page")
    ig = h.m("force_trigger_ignored")
    assert len(ig) == 1 and ig[0]["reason"] == "before_2nd_wrong_reply" and ig[0]["turn"] == 1
    assert not h.m("trigger_point")
    assert h.dash[-1] == {"type": "force_trigger_result", "ok": False, "reason": "before_2nd_wrong_reply",
                          "via": "key_participant_page"}
    await h.say(HELP2)                                    # 2nd wrong reply
    await h.orch.force_trigger(None, via="key_participant_page")
    tp = h.m("trigger_point")
    assert len(tp) == 1 and tp[0]["source"] == "manual" and tp[0]["turn"] == 2
    assert h.dash[-1]["ok"] is True and h.dash[-1]["turn"] == 2
    assert [m["via"] for m in h.m("force_trigger_pressed")] == ["key_participant_page"] * 2
    await h.orch.force_trigger(None)                       # pressing again changes nothing
    assert h.m("force_trigger_ignored")[-1]["reason"] == "already_triggered"
    await h.say("ok")
    assert h.kinds()[-1] == "repair_help_F1"


@pytest.mark.asyncio
async def test_e1_manual_trigger_without_failure_is_ignored():
    h = Harness(repair_f1=True)
    await h.orch.force_trigger(None)
    assert h.m("force_trigger_ignored")[0]["reason"] == "no_open_failure"
