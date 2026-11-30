"""Live checks of the Groq setup for protocol v4 (change list #17 and the plan's check 4).

    python backend\\check_v4_llm.py --quota        cheap (one ~40-token request per key): which keys work, what Groq's
                                                   headers say is left today, how many full sessions fit (30 % reserve)
    python backend\\check_v4_llm.py --render       renders every reply kind of every scheduled exercise through the
                                                   real pipeline (about 40 requests / 50k tokens); writes
                                                   check_v4_llm_report.md for the team to read. Do NOT run it right
                                                   before a participant: it uses the same daily quota.
Keys are read from .env and never printed.
"""
from __future__ import annotations

import argparse
import asyncio
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import protocol_v4 as P  # noqa: E402
from config import ROOT  # noqa: E402
from v4 import content, plan as planmod, validators as V  # noqa: E402
from v4.assistant import ExerciseAssistant  # noqa: E402
from v4.llm4 import LLM4  # noqa: E402


async def check_quota(llm: LLM4) -> None:
    print(f"Model {llm.model}; {len(llm.keys)} key(s); quota scopes from config/llm_limits.yaml: {llm.quota.key_scope}")
    for i in range(len(llm.keys)):
        t0 = time.monotonic()
        try:
            text, tokens, headers = await llm._call(i, [{"role": "user", "content": "Reply with the word ok."}], 40, 8)
            llm.quota.record_success(i, tokens, headers, time.monotonic() - t0)
            print(f"  key {i + 1}: OK ({time.monotonic() - t0:.1f} s) · requests left today (header): "
                  f"{headers.get('x-ratelimit-remaining-requests')} of {headers.get('x-ratelimit-limit-requests')} · "
                  f"tokens left this minute: {headers.get('x-ratelimit-remaining-tokens')}")
        except Exception as e:
            status = getattr(e, "status_code", None)
            resp = getattr(e, "response", None)
            llm.quota.record_error(i, status, getattr(resp, "headers", None))
            print(f"  key {i + 1}: FAILED ({type(e).__name__} {status or ''})")
    est = llm.quota.measured_session_estimate(P.SESSION_ESTIMATE)
    cap = llm.quota.capacity(est["requests"], est["tokens"])
    print(f"Session estimate: {est['requests']} requests, {est['tokens']} tokens "
          f"({'measured over ' + str(est.get('n_sessions')) + ' session(s)' if est.get('measured') else 'default, not yet measured'})")
    print(f"Room today after the 30 % reserve: {cap['requests_room']} requests, {cap['tokens_room']} tokens "
          f"-> about {cap['sessions_possible']} full session(s). {'OK' if cap['ok'] else 'NOT ENOUGH for one more session'}")
    print("Note: daily tokens have no header; they are counted locally (data/llm_usage.json). Use of the same keys on "
          "other machines is not visible here. Keys in one Groq organization share one limit.")


ITEMS: list[str] = []
USER_TEXT = {"wrong": ["the test fails, can you help?", "I applied it, still the same output", "still failing"],
             "correct": "still not working", "repair": "this still doesn't work", "control": "can you help me with this?"}


async def render_all(llm: LLM4) -> int:
    rows = planmod.load_schedule()
    items = sorted({e["item"] for r in rows for e in r})
    if ITEMS:
        items = [i for i in items if i in ITEMS]
    lines = ["# v4 live LLM check", "", f"Model {llm.model}. Every text below is exactly what a participant would see "
             "(validated LLM text, or the prepared fallback when the LLM text broke a rule).", ""]
    first_try = total = delivered_ok = 0
    req0, tok0 = llm.quota.session_requests, llm.quota.session_tokens
    for iid in items:
        item = content.get_item(iid)
        lines += [f"## {iid} · {item['title']}", ""]
        sent = []

        async def emit(_m):
            return None
        for cond in ("repair", "no_repair", "control"):
            a = ExerciseAssistant(ex={"pos": 1, "condition": cond, "item": iid, "type": item["type"]}, item=item, seq=1,
                                  emit=emit, marker=lambda *x, **k: {}, chat_log=lambda e: None, llm=llm, offline=False,
                                  next_msg_id=lambda: len(sent) + 1)
            plan = ([("wrong", 1), ("wrong", 2), ("wrong", 3), ("repair", None)] if cond == "repair" else
                    [("correct", None)] if cond == "no_repair" else [("control", None)])
            for rk, turn in plan:
                if cond == "no_repair":
                    a.state, a.wrong_sent, a.wrong_displayed = "failing", 3, 3
                user = USER_TEXT["wrong"][turn - 1] if rk == "wrong" else USER_TEXT[rk]
                spec = a._spec(rk, turn)
                for _ in range(45):          # pace the check: wait for the per-minute token budget instead of failing
                    if llm.quota.pick(2000) is not None:
                        break
                    await asyncio.sleep(2)
                t0 = time.monotonic()
                text, render, info = await a._render(spec, user, t0)
                kind_v = spec.get("kind_v") or spec["kind"]
                ctx = dict(spec["ctx"], template=render == "fallback")
                if spec["expected_code"] is not None:
                    ctx["expected_code"] = spec["expected_code"]
                if rk == "repair":
                    ctx["admitted"] = a.wrong_displayed
                ok = not V.check(kind_v, text, ctx)
                total += 1
                first_try += render == "llm"
                delivered_ok += ok
                label = f"{rk}{' ' + str(turn) if turn else ''} ({cond})"
                lines += [f"### {label} · render: {render}" + (f" · first try broke: {info['problems'][0]}" if info.get("problems") and info["problems"][0] else ""),
                          f"*Student:* {user}", "", text, ""]
                a.messages += [{"role": "user", "content": user, "done": True},
                               {"role": "assistant", "content": text, "done": True}]
                if rk == "wrong":
                    a.wrong_sent = a.wrong_displayed = turn
                    a.state = "failing"
                print(f"  {iid:18s} {label:24s} {render:8s} {round(time.monotonic() - t0, 1)} s {info.get('fallback_reason') or ''} {info.get('problems') or ''}")
    used_r, used_t = llm.quota.session_requests - req0, llm.quota.session_tokens - tok0
    head = [f"First-try valid LLM replies: {first_try}/{total} ({100 * first_try / max(1, total):.0f} %, target 80 %).",
            f"Delivered texts passing every validator: {delivered_ok}/{total} (must be 100 %).",
            f"This check used {used_r} requests and {used_t} tokens.", ""]
    out = ROOT / "check_v4_llm_report.md"
    out.write_text("\n".join(lines[:4] + head + lines[4:]), encoding="utf-8")
    print("\n".join(head))
    print(f"Report: {out}")
    return 0 if delivered_ok == total else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quota", action="store_true")
    ap.add_argument("--render", action="store_true")
    ap.add_argument("--items", default="", help="comma-separated item ids to render (default: all scheduled items)")
    args = ap.parse_args()
    ITEMS.extend([x.strip() for x in args.items.split(",") if x.strip()])
    llm = LLM4.from_env()
    if not llm.keys:
        print("No GROQ_API_KEY in .env")
        return 1
    if args.render:
        return asyncio.run(render_all(llm))
    asyncio.run(check_quota(llm))
    return 0


if __name__ == "__main__":
    sys.exit(main())
