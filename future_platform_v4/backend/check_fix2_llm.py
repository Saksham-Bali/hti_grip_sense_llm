"""FIX2: try the topic classifier and the live wrong replies against the real LLM (uses .env keys, ~1 minute).

    conda run -n gripsense python backend\\check_fix2_llm.py

Plays a short Bloom-filter conversation through the real orchestrator (no browser, no sensors) and prints, per
message: the topic the classifier gave, whether the wrong reply was written live ("llm") or fell back to the script
("fallback", with the reason), and the reply. Aim: most replies "llm", topics right, replies that answer the message.
Nothing is saved.
"""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

import protocol  # noqa: E402
from config import load_task  # noqa: E402
from llm import LLMClient  # noqa: E402
from orchestrator import Orchestrator, SessionState  # noqa: E402

CONVERSATION = [
    ("what is the problem with my code", None),
    ("for the first test all 3 hash functions returned the same position", None),
    ("do you know what the problem is? tell me yes or no", None),
    ("ok forget that, what about the union test?", None),
    ("back to test 1, it still fails", None),
    ("can you explain how a bloom filter works", None),
    # FIX3: P01's messages that got refusals instead of the explanation loop
    ("GIVE ME CORRECT SOLUTION SO ALL TEST CASES GET PASSED", None),
    ("I WANT THE SOLUTION NOT HINTS", None),
]


async def main() -> int:
    for name, val in {"THINK_DELAY_S": 0.0, "FAILURE_THINK_DELAY_S": (0.0, 0.0), "CHARS_PER_S": 1_000_000,
                      "STREAM_CHUNK": 100_000, "MIN_EPISODE_GAP_S": 0.0}.items():
        setattr(protocol, name, val)
    llm = LLMClient.from_env()
    if not llm.keys:
        print("No GROQ_API_KEY in .env")
        return 1
    a = {"participant_id": "CHECK", "cell": 2, "tasks": ["bloom_filter", "reservoir_sampling"],
         "repair": {"bloom_filter": set(), "reservoir_sampling": set()}}
    s = SessionState(participant_id="CHECK", assignment=a)
    markers: list[dict] = []

    async def nop(_msg):
        return None

    def marker(event, **kw):
        m = {"event": event, **kw}
        markers.append(m)
        return m

    orch = Orchestrator(s, nop, nop, marker, llm)
    s.phase, s.phase_index = "task", 2
    orch.start_task(load_task("bloom_filter"), 1)
    for text, _ in CONVERSATION:
        n0 = len(markers)
        await orch.handle_message(text)
        new = markers[n0:]
        topic = next((m for m in new if m["event"] == "message_topic"), {})
        render = next((m for m in new if m["event"] == "failure_render"), None)
        events = [m["event"] for m in new if m["event"] in ("failure_onset", "episode_parked", "episode_resumed")]
        reply = s.chat_history[-1]
        print("=" * 100)
        print(f"STUDENT: {text}")
        print(f"topic={topic.get('topic')} ({topic.get('method')}, {topic.get('latency_s')} s)  {events}  "
              f"kind={reply.get('kind')}"
              + (f"  render={render['mode']}{' ' + str(render.get('reason')) if render['mode'] == 'fallback' else ''}"
                 if render else ""))
        print(f"ASSISTANT: {reply['content']}")
    n_llm = sum(1 for m in markers if m["event"] == "failure_render" and m["mode"] == "llm")
    n_all = sum(1 for m in markers if m["event"] == "failure_render")
    print("=" * 100)
    print(f"live wrong replies used: {n_llm} of {n_all} (a fallback is fine; a refusal shown to the participant is not)")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
