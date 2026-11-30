"""Groq (OpenAI-compatible) client with key rotation and a fallback model (spec 6.7)."""
from __future__ import annotations

import os
import time

import protocol
from config import ROOT

DEFAULT_BASE_URL = "https://api.groq.com/openai/v1"
DEFAULT_MODEL = "openai/gpt-oss-20b"


def load_env() -> None:
    try:
        from dotenv import load_dotenv
        load_dotenv(ROOT / ".env", override=False)
    except Exception:
        pass


class LLMClient:
    def __init__(self, base_url: str, keys: list[str], model: str, fallback_model: str | None, timeout_s: float):
        self.base_url = base_url
        self.keys = [k for k in keys if k]
        self.model = model
        self.fallback_model = fallback_model or None
        self.timeout_s = timeout_s
        self._clients: dict[int, object] = {}

    @classmethod
    def from_env(cls) -> "LLMClient":
        load_env()
        keys = [os.getenv("GROQ_API_KEY", "").strip(), os.getenv("GROQ_API_KEY_2", "").strip(),
                os.getenv("GROQ_API_KEY_3", "").strip()]
        return cls(
            base_url=os.getenv("LLM_BASE_URL", "").strip() or DEFAULT_BASE_URL,
            keys=keys,
            model=os.getenv("LLM_MODEL", "").strip() or DEFAULT_MODEL,
            fallback_model=os.getenv("LLM_FALLBACK_MODEL", "").strip() or None,
            timeout_s=protocol.LLM_TIMEOUT_S,
        )

    def _client(self, idx: int):
        if idx not in self._clients:
            from openai import AsyncOpenAI
            self._clients[idx] = AsyncOpenAI(api_key=self.keys[idx], base_url=self.base_url,
                                             timeout=self.timeout_s, max_retries=0)
        return self._clients[idx]

    def attempts(self) -> list[tuple[str, int]]:
        order = [(self.model, i) for i in range(len(self.keys))]
        if self.fallback_model and self.keys:
            order.append((self.fallback_model, 0))
        return order

    async def _call(self, model: str, key_index: int, messages: list[dict]) -> str:
        kwargs = dict(model=model, messages=messages, temperature=0, max_tokens=protocol.LLM_MAX_TOKENS)
        if "gpt-oss" in model:
            kwargs["extra_body"] = {"reasoning_effort": "low"}
        resp = await self._client(key_index).chat.completions.create(**kwargs)
        return (resp.choices[0].message.content or "").strip()

    async def complete(self, messages: list[dict]) -> tuple[str, dict]:
        """Returns (text, info). info = {model, key_index, attempts, latency_s, error}; text == "" on total failure."""
        t0 = time.monotonic()
        info = {"model": self.model, "key_index": None, "attempts": 0, "latency_s": 0.0, "error": None}
        if not self.keys:
            info["error"] = "no API key configured"
            return "", info
        errors = []
        for model, idx in self.attempts():
            info["attempts"] += 1
            try:
                text = await self._call(model, idx, messages)
                if text:
                    info.update(model=model, key_index=idx, latency_s=round(time.monotonic() - t0, 3), error=None)
                    return text, info
                errors.append(f"{model}/key{idx + 1}: empty content")
            except Exception as e:  # 429, 5xx, timeout, anything: move on
                errors.append(f"{model}/key{idx + 1}: {type(e).__name__}: {str(e)[:160]}")
        info["latency_s"] = round(time.monotonic() - t0, 3)
        info["error"] = " | ".join(errors)
        return "", info
