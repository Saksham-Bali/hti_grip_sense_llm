"""Check every Groq key and the fallback model (spec 6.7). Never prints the keys.

    python check_llm.py
Exit code 1 if key 1 fails.
"""
from __future__ import annotations

import asyncio
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
try:  # Windows consoles/log files are not UTF-8 by default
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

import protocol  # noqa: E402
from llm import DEFAULT_BASE_URL, DEFAULT_MODEL, load_env  # noqa: E402

MESSAGES = [{"role": "user", "content": "Reply with the single word: ready"}]


async def one(key: str, model: str, base_url: str) -> tuple[bool, str]:
    from openai import AsyncOpenAI
    client = AsyncOpenAI(api_key=key, base_url=base_url, timeout=protocol.LLM_TIMEOUT_S, max_retries=0)
    kwargs = dict(model=model, messages=MESSAGES, temperature=0, max_tokens=50)
    if "gpt-oss" in model:
        kwargs["extra_body"] = {"reasoning_effort": "low"}
    t0 = time.monotonic()
    try:
        raw = await client.chat.completions.with_raw_response.create(**kwargs)
        resp = raw.parse()
        dt = time.monotonic() - t0
        text = (resp.choices[0].message.content or "").strip().replace("\n", " ")
        h = raw.headers
        return True, (f"OK  {dt:5.2f} s  reply={text[:40]!r}  remaining requests={h.get('x-ratelimit-remaining-requests')}"
                      f"  remaining tokens={h.get('x-ratelimit-remaining-tokens')}")
    except Exception as e:
        dt = time.monotonic() - t0
        return False, f"FAIL {dt:5.2f} s  {type(e).__name__}: {str(e)[:200]}"


async def main() -> int:
    load_env()
    base_url = os.getenv("LLM_BASE_URL", "").strip() or DEFAULT_BASE_URL
    model = os.getenv("LLM_MODEL", "").strip() or DEFAULT_MODEL
    fallback = os.getenv("LLM_FALLBACK_MODEL", "").strip()
    keys = [os.getenv(n, "").strip() for n in ("GROQ_API_KEY", "GROQ_API_KEY_2", "GROQ_API_KEY_3")]
    print(f"base_url={base_url}  model={model}  fallback={fallback or '-'}")
    key1_ok = False
    for i, k in enumerate(keys):
        if not k:
            print(f"key {i + 1}: not set")
            continue
        ok, msg = await one(k, model, base_url)
        print(f"key {i + 1} ({model}): {msg}")
        if i == 0:
            key1_ok = ok
    if fallback:
        first = next((k for k in keys if k), "")
        if first:
            ok, msg = await one(first, fallback, base_url)
            print(f"fallback ({fallback}): {msg}")
    else:
        print("fallback: LLM_FALLBACK_MODEL not set")
    return 0 if key1_ok else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
