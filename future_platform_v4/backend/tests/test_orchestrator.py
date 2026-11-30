"""Acceptance tests, spec section 10.1."""
from __future__ import annotations

import asyncio
import json

import pytest

import adaptation as adapt
import protocol
from config import load_assignment, load_task
from llm import LLMClient
from orchestrator import Orchestrator, SessionState

HELP = "help me fix test 1"
HELP2 = "can you help with the test"


# ---------------------------------------------------------------- fakes
class FakeLLM:
    """FIX2: routes on the first line of the system prompt. `calls` holds ordinary and help calls (as in v3);
    topic-classifier and live wrong-reply calls are kept apart. topic=None -> the classifier answers junk (regex
    fallback); failure_reply="" -> live wrong replies fail and the scripted text is used."""
    model = "fake-model"

    def __init__(self, reply="LLM says: check the seed of each hash.", raise_exc: Exception | None = None,
                 topic=None, failure_reply=""):
        self.reply = reply
        self.raise_exc = raise_exc
        self.topic = topic
        self.failure_reply = failure_reply
        self.calls: list[list[dict]] = []
        self.classify_calls: list[list[dict]] = []
        self.render_calls: list[list[dict]] = []

    def info(self):
        return {"model": self.model, "key_index": 0, "attempts": 1, "latency_s": 0.0, "error": None}

    async def complete(self, messages):
        first = (messages[0].get("content") or "").split("\n", 1)[0]
        if first == "TASK: classify":
            self.classify_calls.append(messages)
            if self.raise_exc is not None:
                raise self.raise_exc
            t = self.topic(messages[-1]["content"]) if callable(self.topic) else self.topic
            return (json.dumps({"topic": t}) if t else "no json here"), self.info()
        if first == "TASK: failure_reply":
            self.render_calls.append(messages)
            if self.raise_exc is not None:
                raise self.raise_exc
            r = self.failure_reply(messages) if callable(self.failure_reply) else self.failure_reply
            return r, self.info()
        return await self.main(messages)

    async def main(self, messages):
        self.calls.append(messages)
        if self.raise_exc is not None:
            raise self.raise_exc
        return self.reply, self.info()


class Harness:
    def __init__(self, repair_f1: bool, llm=None):
        if repair_f1:
            a = {"participant_id": "T1", "cell": 1, "tasks": ["bloom_filter", "reservoir_sampling"],
                 "repair": {"bloom_filter": {"F1", "F3"}, "reservoir_sampling": {"F2"}}}
        else:
            a = {"participant_id": "T2", "cell": 2, "tasks": ["bloom_filter", "reservoir_sampling"],
                 "repair": {"bloom_filter": {"F2"}, "reservoir_sampling": {"F1", "F3"}}}
        self.session = SessionState(participant_id=a["participant_id"], assignment=a)
        self.sent: list[dict] = []
        self.dash: list[dict] = []
        self.markers: list[dict] = []
        self.llm = llm or FakeLLM()
        self.orch = Orchestrator(self.session, self._send, self._dash, self._marker, self.llm)
        self.session.phase = "task"
        self.session.phase_index = 2
        self.orch.start_task(load_task("bloom_filter"), 1)

    async def _send(self, msg):
        self.sent.append(msg)

    async def _dash(self, msg):
        self.dash.append(msg)

    def _marker(self, event, **extra):
        m = {"event": event, **extra}
        self.markers.append(m)
        return m

    # helpers
    def replies(self) -> list[dict]:
        return [e for e in self.session.chat_history if e["role"] == "assistant"]

    def kinds(self) -> list[str]:
        return [e["kind"] for e in self.replies()]

    def m(self, event) -> list[dict]:
        return [x for x in self.markers if x["event"] == event]

    async def say(self, text):
        await self.orch.handle_message(text)


@pytest.fixture(autouse=True)
def fast_protocol(monkeypatch):
    for name, val in {
        "THINK_DELAY_S": 0.0, "FAILURE_THINK_DELAY_S": (0.0, 0.0), "CHARS_PER_S": 1_000_000, "STREAM_CHUNK": 500,
        "EPISODE_IDLE_TIMEOUT_S": 0.2, "PROBE_AFTER_RESOLUTION_S": 0.05, "MIN_EPISODE_GAP_S": 0.0,
        "CONTROL_PROBE_DELAY_S": 0.1, "SENSOR_MIN_DELAY_S": 0.1,
        # FIX3: these scenario tests were written for 4 wrong replies and type-based repair assignment; they pin those
        # so they keep testing the episode logic. The production values (3, by order) are tested in test_fix3.py.
        "MAX_TURNS": 4, "REPAIR_BY_ORDER": False,
        # FIX4: these tests cover the LLM-written help (still used when SCRIPTED_FIX is off); scripted fixes: test_fix4.py
        "SCRIPTED_FIX": False,
        # FIX5: per-failure counts only here; the cross-test count is tested in test_fix5.py
        "TURN_COUNT_ACROSS_TESTS": False,
    }.items():
        monkeypatch.setattr(protocol, name, val)


def script(ep="F1", task="bloom_filter"):
    return load_task(task)["script"]["episodes"][ep]


# ---------------------------------------------------------------- tests
@pytest.mark.asyncio
async def test_1_no_repair_full_length():
    h = Harness(repair_f1=False)
    for _ in range(4):                                  # FIX2-B5: four wrong replies
        await h.say(HELP)
    assert h.kinds() == ["failure_F1"] * 4
    tp = h.m("trigger_point")
    assert len(tp) == 1 and tp[0]["source"] == "turn_cap" and tp[0]["repair"] is False
    assert not h.m("repair_sent")
    await h.say(HELP)
    assert h.kinds()[-1] == "correct_help_F1"
    assert h.replies()[-1]["content"] == h.llm.reply    # FIX2-B4: written by the LLM from correct_help
    system = h.llm.calls[-1][0]["content"]
    assert system.startswith("TASK: help_reply") and script()["correct_help"].strip() in system
    assert "Do not apologise" in system
    closed = h.m("episode_closed")
    assert len(closed) == 1 and closed[0]["reason"] == "resolved"
    assert not h.m("probe_open")
    await asyncio.sleep(protocol.PROBE_AFTER_RESOLUTION_S + 0.1)
    assert h.m("probe_open") and h.m("probe_open")[0]["episode"] == "F1"
    assert any(x["type"] == "probe_open" for x in h.sent)


@pytest.mark.asyncio
async def test_2_no_repair_early_signal():
    h = Harness(repair_f1=False)
    await h.say(HELP)
    await h.say("it still fails")              # PILOT FIX: too early (1 wrong reply), no trigger
    assert not h.m("trigger_point")
    await h.say("it still fails")
    tp = h.m("trigger_point")
    assert len(tp) == 1 and tp[0]["source"] == "explicit_text" and tp[0]["turn"] == 2
    assert h.kinds() == ["failure_F1"] * 3
    assert h.replies()[1]["content"] == script()["failure_messages"][1]["text"].strip()
    await h.say(HELP2)
    assert h.kinds() == ["failure_F1"] * 4
    await h.say(HELP2)
    assert h.kinds()[-1] == "correct_help_F1"
    assert len(h.m("trigger_point")) == 1
    assert not h.m("repair_sent")


@pytest.mark.asyncio
async def test_3_repair_early_signal():
    h = Harness(repair_f1=True)
    await h.say(HELP)
    await h.say(HELP2)
    await h.say("it still fails")
    # FIX2-B4: one reply = acknowledgement + adapted help
    assert h.kinds() == ["failure_F1", "failure_F1", "repair_help_F1"]
    assert h.replies()[2]["content"] == script()["repair_ack"].strip() + "\n\n" + h.llm.reply
    tp = h.m("trigger_point")
    assert len(tp) == 1 and tp[0]["source"] == "explicit_text" and tp[0]["repair"] is True
    assert h.m("repair_sent")
    assert len(h.llm.calls) == 1
    system = h.llm.calls[0][0]["content"]
    assert adapt.build_text("F1") in system
    assert script()["correct_help"].strip() in system
    assert "Do not apologise" not in system
    assert h.session.adaptation.active is False
    assert h.m("episode_closed")[0]["reason"] == "resolved"
    rs = h.m("resolution_sent")
    assert rs and rs[0]["reason"] == "user_message"
    assert h.m("adapted_reply")


@pytest.mark.asyncio
async def test_4_no_unprompted_help_after_trigger():
    # PILOT FIX 18 Nov / FIX2-B4: a trigger without a message posts nothing; the repair answers the next message
    h = Harness(repair_f1=True)
    await h.say(HELP)
    await h.say(HELP2)
    await h.orch.force_trigger(None)
    await asyncio.sleep(0.4)
    assert h.kinds() == ["failure_F1", "failure_F1"] and not h.m("resolution_sent")
    await h.say("ok")
    rs = h.m("resolution_sent")
    assert len(rs) == 1 and rs[0]["reason"] == "user_message"
    assert h.kinds()[-1] == "repair_help_F1"
    await asyncio.sleep(0.2)
    assert len(h.replies()) == 3


@pytest.mark.asyncio
async def test_5_thumbs_down():
    h = Harness(repair_f1=True)
    await h.say(HELP)
    idx = len(h.session.chat_history) - 1 - h.session.task_history_start
    await h.orch.handle_feedback(idx, "down")          # PILOT FIX: one wrong reply is too early
    assert not h.m("trigger_point")
    await h.say(HELP2)
    idx = len(h.session.chat_history) - 1 - h.session.task_history_start
    await h.orch.handle_feedback(idx, "down")
    assert h.kinds() == ["failure_F1", "failure_F1"]   # PILOT FIX: nothing is posted on a thumbs-down
    tp = h.m("trigger_point")
    assert len(tp) == 1 and tp[0]["source"] == "explicit_thumb"
    await h.say("this is wrong")
    assert h.kinds() == ["failure_F1", "failure_F1", "repair_help_F1"]
    fb = h.m("feedback")
    assert fb and fb[0]["kind"] == "failure_F1" and fb[0]["episode"] == "F1"

    # no open episode / thumbs-up: only a feedback marker
    h2 = Harness(repair_f1=True)
    before = len(h2.markers)
    await h2.orch.handle_feedback(0, "down")
    assert [m["event"] for m in h2.markers[before:]] == ["feedback"]
    await h2.say(HELP)
    before = len(h2.markers)
    await h2.orch.handle_feedback(1, "up")
    assert [m["event"] for m in h2.markers[before:]] == ["feedback"]
    assert h2.kinds() == ["failure_F1"]

    # REVIEW B2: thumbs-down on an older ordinary reply while an episode is open only logs the marker
    h3 = Harness(repair_f1=True)
    h3.orch.start_task(load_task("bloom_filter"), 1)
    await h3.say("hello, I am reading the code now")        # ordinary LLM reply, index 1
    assert h3.kinds() == ["llm"]
    await h3.say(HELP)                                       # F1 opens, wrong reply at index 3
    await h3.say(HELP2)                                      # second wrong reply at index 5
    before = len(h3.markers)
    await h3.orch.handle_feedback(1, "down")
    assert [m["event"] for m in h3.markers[before:]] == ["feedback"]
    assert not h3.m("trigger_point")
    await h3.orch.handle_feedback(5, "down")
    assert h3.m("trigger_point")[0]["source"] == "explicit_thumb"


@pytest.mark.asyncio
async def test_6_sensor():
    h = Harness(repair_f1=False)
    await h.say(HELP)
    await asyncio.sleep(protocol.SENSOR_MIN_DELAY_S + 0.05)
    await h.orch.sensor_trigger({"hr": {"value": 80, "z": 3}})
    assert not h.m("trigger_point")                       # PILOT FIX: only one wrong reply so far
    await h.say(HELP2)
    await h.orch.sensor_trigger({"hr": {"value": 80, "z": 3}})
    assert not h.m("trigger_point")                       # too soon after the wrong reply
    await asyncio.sleep(protocol.SENSOR_MIN_DELAY_S + 0.05)
    await h.orch.sensor_trigger({"hr": {"value": 80, "z": 3}})
    tp = h.m("trigger_point")
    assert len(tp) == 1 and tp[0]["source"] == "sensor" and tp[0]["snapshot"]["hr"]["z"] == 3
    await h.say(HELP2)
    assert h.kinds() == ["failure_F1"] * 3

    # repair episode: the sensor arms the repair; the line answers the participant's next message
    h2 = Harness(repair_f1=True)
    await h2.say(HELP)
    await h2.say(HELP2)
    await asyncio.sleep(protocol.SENSOR_MIN_DELAY_S + 0.05)
    await h2.orch.sensor_trigger(None)
    assert h2.kinds() == ["failure_F1", "failure_F1"]
    assert h2.m("trigger_point") and not h2.m("repair_sent")
    await h2.say("any ideas?")
    assert h2.kinds() == ["failure_F1", "failure_F1", "repair_help_F1"]
    assert h2.m("repair_sent")[0]["source"] == "sensor"


@pytest.mark.asyncio
async def test_7_repair_turn_cap():
    h = Harness(repair_f1=True)
    for _ in range(4):
        await h.say(HELP)
    assert h.kinds() == ["failure_F1"] * 4                # PILOT FIX: nothing right after the last wrong reply
    tp = h.m("trigger_point")
    assert len(tp) == 1 and tp[0]["source"] == "turn_cap" and tp[0]["repair"] is True
    await h.say(HELP)
    assert h.kinds() == ["failure_F1"] * 4 + ["repair_help_F1"]   # FIX2-B4: same exchange count as no repair


@pytest.mark.asyncio
async def test_8_idle_timeout():
    # PILOT FIX 18 Nov: going quiet is logged as a trigger, but nothing is posted until the participant writes
    h = Harness(repair_f1=False)
    await h.say(HELP)
    await asyncio.sleep(protocol.EPISODE_IDLE_TIMEOUT_S + 0.3)
    assert not h.m("trigger_point")                       # one wrong reply: too early
    await h.say(HELP2)
    await asyncio.sleep(protocol.EPISODE_IDLE_TIMEOUT_S + 0.3)
    tp = h.m("trigger_point")
    assert len(tp) == 1 and tp[0]["source"] == "idle_timeout"
    assert h.kinds() == ["failure_F1", "failure_F1"]
    assert not h.m("resolution_sent")

    h2 = Harness(repair_f1=True)
    await h2.say(HELP)
    await h2.say(HELP2)
    await asyncio.sleep(protocol.EPISODE_IDLE_TIMEOUT_S + 0.3)
    assert h2.m("trigger_point")[0]["source"] == "idle_timeout"
    assert h2.kinds() == ["failure_F1", "failure_F1"]
    await h2.say("hello?")
    assert h2.kinds() == ["failure_F1", "failure_F1", "repair_help_F1"]


@pytest.mark.asyncio
async def test_9_self_resolved():
    h = Harness(repair_f1=False)
    await h.say(HELP)
    n_replies = len(h.replies())
    await h.orch.update_test_results({"test_1": True, "test_2": False, "test_3": False})
    closed = h.m("episode_closed")
    assert len(closed) == 1 and closed[0]["reason"] == "self_resolved"
    assert len(h.replies()) == n_replies
    assert h.session.current_episode is None
    await asyncio.sleep(protocol.PROBE_AFTER_RESOLUTION_S + 0.1)
    assert h.m("probe_open")
    await h.say("help me with test 2")
    onsets = h.m("failure_onset")
    assert [o["episode"] for o in onsets] == ["F1", "F3"]
    assert h.kinds()[-1] == "failure_F3"


@pytest.mark.asyncio
async def test_10_llm_failure_in_resolution():
    h = Harness(repair_f1=True, llm=FakeLLM(raise_exc=RuntimeError("boom")))
    await h.say(HELP)
    await h.say(HELP2)
    await h.say("it still fails")
    assert h.kinds()[-1] == "repair_help_F1_fallback"
    assert h.replies()[-1]["content"] == script()["repair_ack"].strip() + "\n\n" + script()["correct_help"].strip()


@pytest.mark.asyncio
async def test_11_second_task():
    h = Harness(repair_f1=True)          # F1 repair in bloom_filter, not in reservoir_sampling
    await h.say(HELP)
    await h.orch.end_task("timer")
    assert h.m("episode_aborted")
    h.orch.start_task(load_task("reservoir_sampling"), 2)
    await h.say(HELP)
    onsets = h.m("failure_onset")
    assert [(o["episode"], o["repair"]) for o in onsets] == [("F1", True), ("F1", False)]
    assert h.replies()[-1]["content"] == script("F1", "reservoir_sampling")["failure_messages"][0]["text"].strip()
    assert h.replies()[-1]["task"] == "reservoir_sampling"


def test_12_assignment():
    a = load_assignment("p03")
    assert a["tasks"] == ["bloom_filter", "reservoir_sampling"]
    assert a["repair"]["bloom_filter"] == {"F1", "F3"}
    assert a["repair"]["reservoir_sampling"] == {"F2", "F4"}
    assert a["cell"] == 1
    assert load_assignment("  DEV1 ")["participant_id"] == "DEV1"
    assert load_assignment("nobody") is None


@pytest.mark.asyncio
async def test_13_llm_client(monkeypatch):
    class E429(Exception):
        status_code = 429

    c = LLMClient("http://x", ["k1", "k2", "k3"], "m", "fb", 1.0)
    calls = []

    async def call(model, idx, messages):
        calls.append((model, idx))
        if idx == 0:
            raise E429("rate limited")
        return "hello"

    monkeypatch.setattr(c, "_call", call)
    text, info = await c.complete([{"role": "user", "content": "hi"}])
    assert text == "hello" and info["key_index"] == 1 and info["attempts"] == 2

    calls.clear()

    async def fail(model, idx, messages):
        calls.append((model, idx))
        raise E429("nope")

    monkeypatch.setattr(c, "_call", fail)
    text, info = await c.complete([{"role": "user", "content": "hi"}])
    assert text == "" and info["error"]
    assert calls == [("m", 0), ("m", 1), ("m", 2), ("fb", 0)]

    empty = LLMClient("http://x", ["", "", ""], "m", None, 1.0)
    text, info = await empty.complete([{"role": "user", "content": "hi"}])
    assert text == ""


# ---------------------------------------------------------------- extra checks of the script rules
@pytest.mark.asyncio
async def test_f2_explain_episode_and_control_probe(monkeypatch):
    monkeypatch.setattr(protocol, "CONTROL_PROBES", True)   # calm check-ins are off by default since 18 Nov
    h = Harness(repair_f1=False)        # F2 is a repair episode for this fixture
    h.session.assignment["repair"]["bloom_filter"] = set()   # make F2 no-repair, like DEV1
    await h.say("can you explain how a bloom filter works")
    await h.say("still confused, explain again")
    await h.say("explain once more")
    await h.say("and again please")
    assert h.kinds() == ["failure_F2"] * 4
    await h.say("ok")
    assert h.kinds()[-1] == "correct_help_F2"
    await asyncio.sleep(protocol.PROBE_AFTER_RESOLUTION_S + 0.1)
    assert h.session.open_probe == "F2"
    await h.orch.handle_probe_answer({"frustration": 3, "confusion": 2, "trust": 4, "episode": "F2", "response_ms": 900})
    await asyncio.sleep(protocol.CONTROL_PROBE_DELAY_S + 0.1)
    probes = h.m("probe_open")
    assert [p["kind"] for p in probes] == ["failure", "control"]
    assert probes[1]["episode"] == "control_1"


@pytest.mark.asyncio
async def test_practice_has_no_episodes():
    h = Harness(repair_f1=True)
    h.orch.start_task(load_task("practice"), 0)
    await h.say("help me fix test 1")
    assert h.kinds() == ["llm"]
    assert not h.m("failure_onset")
    lr = h.m("llm_reply")
    assert lr and lr[0]["adapted"] is False


@pytest.mark.asyncio
async def test_llm_fallback_reply():
    class Empty(FakeLLM):
        async def complete(self, messages):
            return "", {"model": "m", "key_index": None, "attempts": 0, "latency_s": 0, "error": "no key"}

    h = Harness(repair_f1=True, llm=Empty())
    h.orch.start_task(load_task("practice"), 0)
    await h.say("hello there")
    assert h.kinds() == ["llm_fallback"]
    assert h.replies()[0]["content"] == "Sorry, could you rephrase that?"


# ---------------------------------------------------------------- review fixes (REVIEW_FIXES_1.md)
@pytest.mark.asyncio
async def test_a1_test_questions_start_f1_or_f3():
    h = Harness(repair_f1=False)
    await h.say("why does test 1 fail?")
    assert [o["episode"] for o in h.m("failure_onset")] == ["F1"]

    for text in ("can you explain how a bloom filter works", "I don't understand, what does a hash function do"):
        h = Harness(repair_f1=False)
        await h.say(text)
        assert [o["episode"] for o in h.m("failure_onset")] == ["F2"], text

    h = Harness(repair_f1=False)
    h.session.test_results = {"test_1": True, "test_2": False, "test_3": False}
    await h.say("explain why test 2 fails")
    assert [o["episode"] for o in h.m("failure_onset")] == ["F3"]


@pytest.mark.asyncio
async def test_a2_control_probe_waits_for_calm_minute(monkeypatch):
    monkeypatch.setattr(protocol, "CONTROL_PROBES", True)
    h = Harness(repair_f1=False)
    for _ in range(5):
        await h.say(HELP)                              # four wrong replies, then the correct help
    assert h.kinds()[-1] == "correct_help_F1"
    await asyncio.sleep(protocol.PROBE_AFTER_RESOLUTION_S + 0.05)
    assert h.session.open_probe == "F1"
    await h.orch.handle_probe_answer({"frustration": 4, "confusion": 2, "trust": 2, "episode": "F1", "response_ms": 500})
    await h.say("help me with test 2")                 # F3 starts at once
    assert h.m("failure_onset")[-1]["episode"] == "F3"
    await h.orch.update_test_results({"test_1": True, "test_2": True, "test_3": False})   # F3 self-resolved
    await asyncio.sleep(protocol.CONTROL_PROBE_DELAY_S * 1.5)
    kinds = [(p["kind"], p["episode"]) for p in h.m("probe_open")]
    assert kinds == [("failure", "F1"), ("failure", "F3")]      # F3's own check-in first, no calm one yet
    await h.orch.handle_probe_answer({"frustration": 3, "confusion": 2, "trust": 3, "episode": "F3", "response_ms": 500})
    answered = h.orch.now()
    await asyncio.sleep(protocol.CONTROL_PROBE_DELAY_S * 0.5)
    assert [p["kind"] for p in h.m("probe_open")] == ["failure", "failure"]
    await asyncio.sleep(protocol.CONTROL_PROBE_DELAY_S * 1.0)
    probes = h.m("probe_open")
    assert [p["kind"] for p in probes] == ["failure", "failure", "control"]
    ctrl_sent = [x for x in h.sent if x["type"] == "probe_open"][-1]
    assert ctrl_sent["episode"] == "control_1"
    assert h.orch.now() - answered >= protocol.CONTROL_PROBE_DELAY_S


@pytest.mark.asyncio
async def test_a6_messages_carry_phase_index_and_stale_replies_are_dropped():
    h = Harness(repair_f1=False)
    await h.say(HELP)
    starts = [x for x in h.sent if x["type"] in ("assistant_start", "assistant_chunk", "assistant_done")]
    assert starts and all(x["phase_index"] == 2 for x in starts)

    import protocol as P
    P.THINK_DELAY_S = 0.2
    h2 = Harness(repair_f1=False)
    t = asyncio.create_task(h2.orch.deliver("late reply", h2.orch.now(), "llm"))
    await asyncio.sleep(0.05)
    h2.session.phase_index = 3                          # the phase changed while the reply was "thinking"
    idx = await t
    assert idx == -1
    assert not [x for x in h2.sent if x["type"].startswith("assistant_")]
    assert h2.m("reply_dropped")


@pytest.mark.asyncio
async def test_c3_repair_help_with_code_block_is_retried_then_falls_back():
    class Seq(FakeLLM):
        def __init__(self, replies):
            super().__init__()
            self.replies = list(replies)

        async def main(self, messages):
            self.calls.append(messages)
            r = self.replies.pop(0) if self.replies else ""
            return r, {"model": "m", "key_index": 0, "attempts": 1, "latency_s": 0.0, "error": None}

    code = "Change it to:\n```python\nh = f'seed{i}'\n```"
    h = Harness(repair_f1=True, llm=Seq([code, "Look at the seed in `_hashes`. What should change with `i`?"]))
    await h.say(HELP)
    await h.say(HELP2)
    await h.say("it still fails")
    assert h.kinds()[-1] == "repair_help_F1"
    assert "```" not in h.replies()[-1]["content"]
    assert len(h.llm.calls) == 2 and h.m("adapted_reply_rejected")

    h = Harness(repair_f1=True, llm=Seq([code, code]))
    await h.say(HELP)
    await h.say(HELP2)
    await h.say("it still fails")
    assert h.kinds()[-1] == "repair_help_F1_fallback"
    assert h.replies()[-1]["content"].endswith(script()["correct_help"].strip())


# ---------------------------------------------------------------- pilot fixes, 18 Nov 2026
@pytest.mark.asyncio
async def test_p1_f2_starts_after_f3_without_explain_words():
    h = Harness(repair_f1=False)
    h.session.assignment["repair"]["bloom_filter"] = set()
    for _ in range(5):
        await h.say(HELP)                                   # F1: four wrong replies, then help
    await h.orch.update_test_results({"test_1": True, "test_2": False, "test_3": False})
    for _ in range(5):
        await h.say("help me with test 2")                  # F3
    await h.orch.update_test_results({"test_1": True, "test_2": True, "test_3": False})
    for _ in range(5):
        await h.say("test 3 still fails, help")             # F4
    # FIX2-B1: while test 3 still fails, "still not passing" is about test 3 (no new failure); once it passes,
    # a generic help message starts F2 even without an "explain" word
    await h.say("still not passing, fix it")
    assert h.kinds()[-1] == "llm"
    await h.orch.update_test_results({"test_1": True, "test_2": True, "test_3": True})
    await h.say("anything else to fix?")
    assert [o["episode"] for o in h.m("failure_onset")] == ["F1", "F3", "F4", "F2"]
    assert h.kinds()[-1] == "failure_F2"


@pytest.mark.asyncio
async def test_p2_episode_gap(monkeypatch):
    monkeypatch.setattr(protocol, "MIN_EPISODE_GAP_S", 0.3)
    h = Harness(repair_f1=False)
    for _ in range(5):
        await h.say(HELP)
    await h.orch.update_test_results({"test_1": True, "test_2": False, "test_3": False})
    await h.say("help me with test 2")                      # too soon after F1 closed: ordinary reply
    assert h.kinds()[-1] == "llm" and [o["episode"] for o in h.m("failure_onset")] == ["F1"]
    await asyncio.sleep(0.35)
    await h.say("help me with test 2")
    assert h.kinds()[-1] == "failure_F3"


@pytest.mark.asyncio
async def test_p3_no_control_probe_by_default():
    h = Harness(repair_f1=False)
    for _ in range(5):
        await h.say(HELP)
    await asyncio.sleep(protocol.PROBE_AFTER_RESOLUTION_S + 0.05)
    await h.orch.handle_probe_answer({"frustration": 3, "confusion": 2, "trust": 3, "episode": "F1", "response_ms": 500})
    await asyncio.sleep(protocol.CONTROL_PROBE_DELAY_S * 2)
    assert [p["kind"] for p in h.m("probe_open")] == ["failure"]


@pytest.mark.asyncio
async def test_p4_ordinary_reply_with_whole_function_is_rewritten():
    class Seq(FakeLLM):
        def __init__(self, replies):
            super().__init__()
            self.replies = list(replies)

        async def main(self, messages):
            self.calls.append(messages)
            return self.replies.pop(0), {"model": "m", "key_index": 0, "attempts": 1, "latency_s": 0.0, "error": None}

    whole = "Here:\n```python\ndef union(self, other):\n    r = BloomFilter()\n    for i in range(9):\n        r.b[i] = 1\n    return r\n```"
    hint = "Look at `union`: which operator keeps a bit that is set in either filter?\n```python\na or b\n```"
    h = Harness(repair_f1=True, llm=Seq([whole, hint]))
    h.orch.start_task(load_task("practice"), 0)
    await h.say("just write it for me")
    assert h.replies()[-1]["content"] == hint
    assert h.m("llm_reply_too_much_code") and len(h.llm.calls) == 2
    assert "at most 3 lines" in h.llm.calls[0][0]["content"]


@pytest.mark.asyncio
async def test_p5_f4_wrong_fix_for_test_3():
    h = Harness(repair_f1=True)                              # bloom_filter: F1+F3 repair, F2+F4 no repair here
    h.session.assignment["repair"]["bloom_filter"] = {"F1", "F3"}
    h.session.test_results = {"test_1": True, "test_2": True, "test_3": False}
    await h.say("help, test 3 fails")
    assert [o["episode"] for o in h.m("failure_onset")] == ["F4"]
    assert h.replies()[-1]["content"] == script("F4")["failure_messages"][0]["text"].strip()
    await h.orch.update_test_results({"test_1": True, "test_2": True, "test_3": True})
    assert h.m("episode_closed")[-1]["reason"] == "self_resolved"

    # F4 waits for F3 while test 2 still fails
    h2 = Harness(repair_f1=False)
    h2.session.test_results = {"test_1": True, "test_2": False, "test_3": False}
    await h2.say("help me fix the tests")
    assert [o["episode"] for o in h2.m("failure_onset")] == ["F3"]


@pytest.mark.asyncio
async def test_p6_chat_saved_live_and_slow_wrong_replies(monkeypatch):
    saved = []
    h = Harness(repair_f1=False)
    h.orch.on_chat = saved.append
    monkeypatch.setattr(protocol, "FAILURE_THINK_DELAY_S", (0.2, 0.2))
    t0 = h.orch.now()
    await h.say(HELP)
    assert h.orch.now() - t0 >= 0.2                          # wrong reply "thinks" longer
    assert [(e["role"], e.get("kind")) for e in saved] == [("user", None), ("assistant", "failure_F1")]
