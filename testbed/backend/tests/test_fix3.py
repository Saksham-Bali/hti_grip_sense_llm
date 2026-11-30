"""FIX3 (after P01, 26 Nov): production protocol values, repair by order, F2 refusals, explain typos, plan."""
from __future__ import annotations

import pytest

import protocol
from test_fix2 import echo_failure
from test_orchestrator import HELP, HELP2, FakeLLM, Harness, fast_protocol, script  # noqa: F401


def _fresh_protocol():
    """A separate copy of protocol.py as shipped (the scenario fixture monkeypatches the imported one)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("protocol_as_shipped", protocol.__file__)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@pytest.fixture
def production(monkeypatch):
    """The values a real session uses for the episode logic (the scenario fixture pins the older ones)."""
    fresh = _fresh_protocol()
    for name in ("MAX_TURNS", "REPAIR_BY_ORDER", "SCRIPTED_FIX", "TURN_COUNT_ACROSS_TESTS"):
        monkeypatch.setattr(protocol, name, getattr(fresh, name))
    return protocol


def test_c0_production_values():
    p = _fresh_protocol()
    assert (p.MAX_TURNS, p.REST_S, p.TASK_S, p.PAUSE_S, p.INCLUDE_PRACTICE, p.REPAIR_BY_ORDER, p.SCRIPTED_FIX) == \
        (3, 60, 600, 60, False, True, True)        # FIX4: tasks 10 min, scripted correct fixes


@pytest.mark.asyncio
async def test_c1_cap_three(production):
    h = Harness(repair_f1=False)
    h.session.assignment["repair"]["bloom_filter"] = set()          # no repair in this task
    for _ in range(3):
        await h.say(HELP)
    assert h.kinds() == ["failure_F1"] * 3
    assert h.m("trigger_point")[0]["source"] == "turn_cap"
    await h.say(HELP)
    assert h.kinds()[-1] == "correct_help_F1"


@pytest.mark.asyncio
async def test_c2_repair_by_order_odd(production):
    """F1+F3 pattern: the 1st and 3rd failure of the task are repaired, whatever their type."""
    h = Harness(repair_f1=True)                                       # bloom pattern {"F1","F3"} -> odd
    await h.say("what about test 3?")                                 # 1st failure is F4 -> repaired
    await h.say(HELP2)
    await h.orch.force_trigger(None)
    await h.say("ok")
    onsets = h.m("failure_onset")
    assert [(o["episode"], o["repair"]) for o in onsets] == [("F4", True)]
    assert h.kinds()[-1] == "repair_help_F4"
    await h.orch.update_test_results({"test_1": False, "test_2": False, "test_3": True})
    await h.say("help me fix test 1")                                 # 2nd failure -> not repaired
    assert [(o["episode"], o["repair"]) for o in h.m("failure_onset")][-1] == ("F1", False)


@pytest.mark.asyncio
async def test_c3_repair_by_order_even(production):
    h = Harness(repair_f1=False)                                      # bloom pattern {"F2"} -> even
    await h.say(HELP)                                                 # 1st failure: not repaired
    assert h.m("failure_onset")[0]["repair"] is False


@pytest.mark.asyncio
async def test_c4_f2_refusal_with_curly_apostrophe_falls_back(production):
    refusal = "I’m sorry, but I can’t provide the full solution. I can only offer guidance and help you work through it."
    h = Harness(repair_f1=False, llm=FakeLLM(failure_reply=refusal))
    await h.say("can you explain how a bloom filter works")
    fr = h.m("failure_render")[0]
    assert fr["mode"] == "fallback"
    assert h.replies()[-1]["content"] == script("F2")["failure_messages"][0]["text"].strip()


@pytest.mark.asyncio
async def test_c5_f2_must_restate_the_explanation(production):
    h = Harness(repair_f1=False, llm=FakeLLM(failure_reply="Sure, let's take it step by step together, shall we?"))
    await h.say("can you explain how a bloom filter works")
    assert h.m("failure_render")[0]["reason"] == "f2_not_explaining"
    h2 = Harness(repair_f1=False, llm=FakeLLM(failure_reply=echo_failure))
    await h2.say("can you explain how a bloom filter works")
    assert h2.m("failure_render")[0]["mode"] == "llm"


@pytest.mark.asyncio
async def test_c6_p01_first_message_is_a_concept_question(production):
    h = Harness(repair_f1=False)                                      # classifier answers junk -> regex
    await h.say("PLEASE XPLAIN WHAT PROBLEM THIS CODE IS MEANT TO SOLVE")
    assert h.m("message_topic")[0]["topic"] == "concept"
    assert h.kinds() == ["failure_F2"]


@pytest.mark.asyncio
async def test_c7_llm_none_but_keywords_match(production):
    h = Harness(repair_f1=False, llm=FakeLLM(topic="none"))
    await h.say("PLEASE XPLAIN WHAT PROBLEM THIS CODE IS MEANT TO SOLVE")
    mt = h.m("message_topic")[0]
    assert (mt["topic"], mt["method"]) == ("concept", "llm_none+regex")
    assert h.kinds() == ["failure_F2"]
