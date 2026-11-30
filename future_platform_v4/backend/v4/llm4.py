"""Groq (OpenAI-compatible) client for v4: every call goes through the QuotaManager (change #17).

complete() never raises and never waits past the given deadline: it returns ("", info) when no key has capacity,
all keys fail, or time runs out, and the caller then uses a validated local fallback.
"""
from __future__ import annotations

import asyncio
import os
import time

import protocol_v4 as P
from llm import DEFAULT_BASE_URL, DEFAULT_MODEL, load_env
from v4.quota import QuotaManager


def estimate_tokens(messages: list[dict], max_out: int) -> int:
    chars = sum(len(m.get("content") or "") for m in messages)
    return int(chars / 3.6) + min(max_out, 300)


class LLM4:
    def __init__(self, base_url: str, keys: list[str], model: str, quota: QuotaManager | None = None):
        self.base_url = base_url
        self.keys = [k for k in keys if k]
        self.model = model
        self.quota = quota or QuotaManager(len(self.keys))
        self._clients: dict[int, object] = {}

    @classmethod
    def from_env(cls) -> "LLM4":
        load_env()
        keys = [os.getenv(n, "").strip() for n in ("GROQ_API_KEY", "GROQ_API_KEY_2", "GROQ_API_KEY_3")]
        keys = [k for k in keys if k]
        return cls(base_url=os.getenv("LLM_BASE_URL", "").strip() or DEFAULT_BASE_URL, keys=keys,
                   model=os.getenv("LLM_MODEL", "").strip() or DEFAULT_MODEL)

    @property
    def available(self) -> bool:
        return bool(self.keys)

    def _client(self, idx: int):
        if idx not in self._clients:
            from openai import AsyncOpenAI
            self._clients[idx] = AsyncOpenAI(api_key=self.keys[idx], base_url=self.base_url, max_retries=0)
        return self._clients[idx]

    async def _call(self, idx: int, messages: list[dict], max_tokens: int, timeout: float):
        kwargs = dict(model=self.model, messages=messages, temperature=0.3, max_tokens=max_tokens, timeout=timeout)
        if "gpt-oss" in self.model:
            kwargs["extra_body"] = {"reasoning_effort": "low"}
        raw = await self._client(idx).chat.completions.with_raw_response.create(**kwargs)
        resp = raw.parse()
        text = (resp.choices[0].message.content or "").strip()
        usage = getattr(resp, "usage", None)
        tokens = int(getattr(usage, "total_tokens", 0) or 0) or estimate_tokens(messages, max_tokens)
        return text, tokens, raw.headers

    async def complete(self, messages: list[dict], deadline: float, max_tokens: int | None = None) -> tuple[str, dict]:
        """deadline is a time.monotonic() value. info: {key, attempts, latency_s, tokens, error, error_kind}."""
        max_tokens = max_tokens or P.LLM_MAX_TOKENS
        t0 = time.monotonic()
        info = {"key": None, "attempts": 0, "latency_s": 0.0, "tokens": 0, "error": None, "error_kind": None}
        if not self.keys:
            info.update(error="no API key configured", error_kind="no_key")
            return "", info
        est = estimate_tokens(messages, max_tokens)
        tried: set[int] = set()
        errors = []
        while True:
            left = deadline - time.monotonic()
            if left < 1.0:
                info["error_kind"] = info["error_kind"] or "deadline"
                break
            idx = self.quota.pick(est, exclude=tried)
            if idx is None:
                info["error_kind"] = info["error_kind"] or "no_capacity"
                break
            tried.add(idx)
            info["attempts"] += 1
            t1 = time.monotonic()
            try:
                text, tokens, headers = await asyncio.wait_for(
                    self._call(idx, messages, max_tokens, min(P.LLM_CALL_TIMEOUT_S, left)), timeout=left)
                self.quota.record_success(idx, tokens, headers, time.monotonic() - t1)
                if text:
                    info.update(key=idx + 1, tokens=tokens, latency_s=round(time.monotonic() - t0, 3), error=None,
                                error_kind=None)
                    return text, info
                errors.append(f"key{idx + 1}: empty")
                info["error_kind"] = "empty"
            except asyncio.TimeoutError:
                self.quota.record_error(idx, None, None, kind="timeout")
                errors.append(f"key{idx + 1}: timeout")
                info["error_kind"] = "timeout"
            except Exception as e:  # openai.APIStatusError (429, 5xx, 401), connection errors, anything
                status = getattr(e, "status_code", None)
                resp = getattr(e, "response", None)
                headers = getattr(resp, "headers", None)
                self.quota.record_error(idx, status, headers, kind="error")
                errors.append(f"key{idx + 1}: {type(e).__name__} {status or ''}".strip())
                info["error_kind"] = "rate_limited" if status == 429 else ("auth" if status in (401, 403) else "error")
            if len(tried) >= len(self.keys):
                break
        info["latency_s"] = round(time.monotonic() - t0, 3)
        info["error"] = " | ".join(errors) or info["error_kind"]
        return "", info
