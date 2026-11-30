"""FIX5 (28 Nov): the wrong-reply count carries across test cases. A participant who got wrong replies on test 1 and
moved to test 2 just before the trigger / the reply limit used to start again at 0 and could loop forever."""
from __future__ import annotations

import pytest

from test_fix3 import production  # noqa: F401
from test_orchestrator import HELP, Harness, fast_protocol, script  # noqa: F401

T2 = "ok forget that, help me fix test 2"
T3 = "ok forget that, what about test 3?"


def fix_of(ep):
    return script(ep)["correct_fix"].strip()


@pytest.mark.asyncio
async def test_e1_no_repair_switch_after_cap_gets_correct_code(production):
    h = Harness(repair_f1=False)
    h.session.assignment["repair"]["bloom_filter"] = set()          # no repair in this task
    await h.say(HELP)
    await h.say(HELP)
    await h.say(T2)                                                  # 3rd wrong reply, now on test 2
    await h.say("still failing")                                     # was: 2 more wrong replies on test 2
    assert h.kinds() == ["failure_F1", "failure_F1", "failure_F3", "correct_help_F3"]
    assert h.replies()[-1]["content"] == fix_of("F3")
    assert [m["streak"] for m in h.m("failure_turn")] == [1, 2, 3]


@pytest.mark.asyncio
async def test_e2_repair_complaint_after_switch_triggers(production):
    h = Harness(repair_f1=True)              # odd pattern; test 1 is left after 1 reply, so test 3 is the 1st counted
    await h.say(HELP)                                                # 1 wrong on test 1
    await h.say(T3)                                                  # 1 wrong on test 3 (repaired) -> 2 in a row
    await h.say("STILL NO TEST CASE PASSING, GIVE THE CORRECT FIX")             # was ignored: test 3 had only 1 wrong reply
    tp = h.m("trigger_point")[-1]
    assert (tp["episode"], tp["source"], tp["turn"], tp["streak"]) == ("F4", "explicit_text", 1, 2)
    assert h.kinds() == ["failure_F1", "failure_F4", "repair_help_F4"]
    assert h.replies()[-1]["content"].endswith(fix_of("F4"))


@pytest.mark.asyncio
async def test_e2b_repair_switch_after_cap(production):
    h = Harness(repair_f1=False)
    await h.say(HELP)
    await h.say(HELP)                                                # 2 wrong on test 1
    await h.say(T3)                                                  # 3rd wrong in a row, on test 3 (repaired)
    assert h.m("trigger_point")[-1]["source"] == "turn_cap"
    await h.say("ok?")
    assert h.kinds() == ["failure_F1", "failure_F1", "failure_F4", "repair_help_F4"]


@pytest.mark.asyncio
async def test_e3_manual_trigger_accepted_after_switch(production):
    h = Harness(repair_f1=True)
    await h.say(HELP)                                                # 1 wrong on test 1
    await h.say(T3)                                                  # 1 wrong on test 3 -> 2 in a row
    await h.orch.force_trigger(None, via="key_participant_page")
    tp = h.m("trigger_point")
    assert len(tp) == 1 and tp[0]["episode"] == "F4" and tp[0]["streak"] == 2


@pytest.mark.asyncio
async def test_e4_count_resets_after_correct_help(production):
    h = Harness(repair_f1=False)
    h.session.assignment["repair"]["bloom_filter"] = set()
    for _ in range(4):
        await h.say(HELP)                                            # 3 wrong + correct code for test 1
    assert h.kinds()[-1] == "correct_help_F1"
    assert h.orch.s.wrong_streak == 0
    await h.say(T3)
    assert h.kinds()[-1] == "failure_F4"                             # new run starts at 1, not straight to code
    assert h.m("failure_turn")[-1]["streak"] == 1
