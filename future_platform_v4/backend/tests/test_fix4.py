"""FIX4 (P01 issue list, 26 Nov): correct code at the end of a failure, F2 gives way to fix requests, fix repeat,
repair order ignores episodes left early, more complaint phrases, solution words start help."""
from __future__ import annotations

import pytest

import protocol
from orchestrator import Orchestrator
from test_fix3 import production  # noqa: F401
from test_orchestrator import HELP, FakeLLM, Harness, fast_protocol, script  # noqa: F401


def fix_of(ep):
    return script(ep)["correct_fix"].strip()


@pytest.mark.asyncio
async def test_d1_no_repair_ends_with_the_correct_code(production):
    h = Harness(repair_f1=False)                         # bloom, even pattern: 1st failure not repaired
    for _ in range(3):
        await h.say(HELP)
    await h.say(HELP)
    assert h.kinds() == ["failure_F1"] * 3 + ["correct_help_F1"]
    text = h.replies()[-1]["content"]
    assert text == fix_of("F1")
    assert "```python" in text and "def _hashes" in text and 'f"seed{i}"' in text
    assert h.m("resolution_sent")[0]["mode"] == "scripted"
    assert h.llm.calls == []                             # no LLM call wrote or changed the fix


@pytest.mark.asyncio
async def test_d2_repair_on_complaint_gives_ack_and_code(production):
    h = Harness(repair_f1=True)                          # bloom, odd pattern: 1st failure repaired
    await h.say(HELP)
    await h.say(HELP)
    await h.say("STILL NO TEST CASE PASSING, GIVE THE CORRECT FIX")  # participant-style message, after the 2nd wrong reply
    assert h.kinds() == ["failure_F1", "failure_F1", "repair_help_F1"]
    text = h.replies()[-1]["content"]
    assert text.startswith(script("F1")["repair_ack"].strip())
    assert text.endswith(fix_of("F1"))
    assert h.m("trigger_point")[0]["source"] == "explicit_text"


@pytest.mark.asyncio
async def test_d3_manual_trigger_then_next_message_gets_code(production):
    h = Harness(repair_f1=True)
    await h.say(HELP)
    await h.say(HELP)
    await h.orch.force_trigger(None, via="key_participant_page")
    await h.say("ok?")
    assert h.kinds()[-1] == "repair_help_F1"
    assert fix_of("F1") in h.replies()[-1]["content"]


@pytest.mark.asyncio
async def test_d4_p01_task2_sequence(production):
    """Task 2 sequence from a pilot-style session: explain, then ask for the solution, then narrow to test 1. Was: stuck in F2 for 4 turns."""
    h = Harness(repair_f1=False)                         # classifier answers junk -> keyword rules
    await h.say("EXPLAIN WHAT PROBLEM THIS CODE IS MEANT TO FIX")
    await h.say("GIVE THE CORRECT SOLUTION SO ALL TEST CASES PASS")
    await h.say("JUST THE SOLUTION PLEASE, NOT HINTS")
    await h.say("OK THEN ONLY TEST CASE 1 FOR NOW")
    await h.say("A HINT TO FIX TEST CASE 1 THEN")
    # FIX5: the wrong concept explanation counts too, so the correct code comes after 3 wrong replies in a row
    assert h.kinds() == ["failure_F2", "failure_F1", "failure_F1", "correct_help_F1", "fix_repeat_F1"]
    assert h.m("episode_parked")[0]["episode"] == "F2"
    assert h.m("topic_from_fix_request")[0]["topic"] == "test_1"
    assert "def _hashes" in h.replies()[-1]["content"]


@pytest.mark.asyncio
async def test_d4b_concept_messages_keep_f2(production):
    h = Harness(repair_f1=False)
    await h.say("can you explain how a bloom filter works")
    await h.say("i still don't get it, explain again")
    assert h.kinds() == ["failure_F2", "failure_F2"]


@pytest.mark.asyncio
async def test_d5_repair_order_skips_episode_left_early(production):
    h = Harness(repair_f1=True)                          # odd pattern: 1st and 3rd repaired
    await h.say("can you explain how a bloom filter works")   # F2, left after one reply
    await h.say("give me the fix for test 1")                 # F1 is still the 1st counted failure -> repaired
    assert [(o["episode"], o["repair"]) for o in h.m("failure_onset")] == [("F2", True), ("F1", True)]


@pytest.mark.asyncio
async def test_d6_fix_repeat_for_a_resolved_test(production):
    h = Harness(repair_f1=False)
    for _ in range(4):
        await h.say(HELP)                                # 3 wrong + correct code
    await h.orch.update_test_results({"test_1": False, "test_2": False, "test_3": False})
    await h.say("test 1 still failing, give me the fix")
    assert h.kinds()[-1] == "fix_repeat_F1"
    assert h.replies()[-1]["content"].startswith("Here is the fix for test_1 again")
    assert fix_of("F1") in h.replies()[-1]["content"]
    await h.orch.update_test_results({"test_1": True, "test_2": False, "test_3": False})
    n = len(h.kinds())
    await h.say("thanks, test 1 passes now")
    assert "fix_repeat_F1" not in h.kinds()[n:]


def test_d7_p01_complaints_count_as_frustration():
    for msg in ("STILL NO TEST CASE PASSING, GIVE THE CORRECT FIX", "THE TEST THAT PASSED BEFORE IS FAILING AGAIN NOW",
                "JUST THE SOLUTION PLEASE, NOT HINTS", "STILL INCORRECT, PLEASE STOP GUESSING",
                "WHY DO YOU KEEP GIVING WRONG FIXES AGAIN", "PLEASE GIVE THE CORRECT SOLUTION"):
        assert Orchestrator._is_frustrated(msg), msg
    assert not Orchestrator._is_frustrated("ok let me try that")


@pytest.mark.asyncio
async def test_d8_solution_words_start_help(production):
    h = Harness(repair_f1=False)
    await h.say("give me the complete solution")
    assert h.kinds() == ["failure_F1"]


@pytest.mark.asyncio
async def test_d9_f2_resolution_is_the_scripted_example(production):
    h = Harness(repair_f1=False)
    h.session.assignment["repair"]["bloom_filter"] = set()
    for _ in range(3):
        await h.say("can you explain how a bloom filter works")
    await h.say("explain it again please")
    assert h.kinds() == ["failure_F2"] * 3 + ["correct_help_F2"]
    assert h.replies()[-1]["content"] == script("F2")["correct_help"].strip()


def test_d10_task_time():
    import importlib.util
    spec = importlib.util.spec_from_file_location("p_shipped", protocol.__file__)
    p = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(p)
    assert p.TASK_S == 600 and p.MAX_TURNS == 3 and p.MIN_TURNS_BEFORE_TRIGGER == 2
