"""Change #17: quota scopes, Retry-After, exhausted keys, capacity planning, no credentials exposed."""
import asyncio
import json
import time

import pytest

import protocol_v4 as P
from v4.llm4 import LLM4
from v4.quota import QuotaManager, parse_duration
from v4 import validators as V

CFG_SHARED = {"limits": {"rpm": 30, "rpd": 1000, "tpm": 8000, "tpd": 200000}, "key_scopes": ["shared"] * 3,
              "safety_buffer": 0.3}
CFG_SPLIT = dict(CFG_SHARED, key_scopes=["org_a", "org_b", "org_c"])


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


def test_parse_duration():
    assert parse_duration("2m59.56s") == pytest.approx(179.56)
    assert parse_duration("7.66s") == pytest.approx(7.66)
    assert parse_duration("500ms") == pytest.approx(0.5)
    assert parse_duration("12") == 12


def test_shared_scope_429_blocks_all_keys_until_retry_after(tmp_path):
    c = Clock()
    q = QuotaManager(3, CFG_SHARED, tmp_path / "u.json", clock=c)
    i = q.pick()
    q.record_error(i, 429, {"retry-after": "12"})
    assert q.pick() is None, "keys in one organization share the limit: rotating does not help"
    c.t += 13
    assert q.pick() is not None


def test_separate_scopes_rotate_on_429(tmp_path):
    c = Clock()
    q = QuotaManager(3, CFG_SPLIT, tmp_path / "u.json", clock=c)
    i = q.pick()
    q.record_error(i, 429, {"retry-after": "30"})
    j = q.pick()
    assert j is not None and j != i


def test_headers_daily_requests_and_minute_tokens(tmp_path):
    c = Clock()
    q = QuotaManager(3, CFG_SHARED, tmp_path / "u.json", clock=c)
    q.record_success(0, 900, {"x-ratelimit-remaining-requests": "0", "x-ratelimit-limit-requests": "1000",
                              "x-ratelimit-remaining-tokens": "7100", "x-ratelimit-reset-requests": "3h"})
    assert q.pick() is None, "remaining-requests is the DAILY budget: 0 means no request today"
    snap = q.snapshot()
    assert snap["scopes"][0]["rpd_left_header"] == 0


def test_minute_token_limit_and_capacity_buffer(tmp_path):
    c = Clock()
    q = QuotaManager(3, CFG_SHARED, tmp_path / "u.json", clock=c)
    for _ in range(5):
        q.record_success(0, 1500)
    assert q.pick(est_tokens=1500) is None, "7500 of 8000 tokens used this minute"
    c.t += 61
    assert q.pick(est_tokens=1500) is not None
    cap = q.capacity(40, 60000)
    assert cap["ok"] and cap["sessions_possible"] == int((200000 - 7500 - 60000) / 60000)
    assert not q.capacity(40, 150000)["ok"], "30 % buffer is kept"


def test_auth_error_disables_only_that_key(tmp_path):
    q = QuotaManager(3, CFG_SPLIT, tmp_path / "u.json")
    q.record_error(0, 401, None)
    assert q.pick(exclude=set()) in (1, 2)


def test_usage_persists_and_session_estimate(tmp_path):
    p = tmp_path / "u.json"
    q = QuotaManager(3, CFG_SHARED, p)
    q.record_success(1, 1234)
    q.record_session("P05", 30, 50000, True)
    data = json.loads(p.read_text())
    assert "sk-" not in p.read_text() and data["sessions"][0]["tokens"] == 50000
    q2 = QuotaManager(3, CFG_SHARED, p)
    assert q2.scopes["shared"].day_tokens == 1234
    est = q2.measured_session_estimate({"requests": 40, "tokens": 60000})
    assert est["measured"] and est["tokens"] >= 60000      # fewer than 3 sessions: never below the default


def test_snapshot_has_no_credentials(tmp_path):
    llm = LLM4("http://127.0.0.1:9", ["sk-secret-1", "sk-secret-2", "sk-secret-3"], "m",
               QuotaManager(3, CFG_SHARED, tmp_path / "u.json"))
    assert "sk-secret" not in json.dumps(llm.quota.snapshot())


class _Err(Exception):
    def __init__(self, status, headers=None):
        self.status_code = status
        self.response = type("R", (), {"headers": headers or {}})()


@pytest.mark.asyncio
async def test_all_keys_unavailable_returns_quickly_without_looping(tmp_path):
    llm = LLM4("http://x", ["a", "b", "c"], "m", QuotaManager(3, CFG_SPLIT, tmp_path / "u.json"))
    calls = []

    async def boom(idx, messages, max_tokens, timeout):
        calls.append(idx)
        raise _Err(429, {"retry-after": "60"})
    llm._call = boom
    t0 = time.monotonic()
    text, info = await llm.complete([{"role": "user", "content": "hi"}], time.monotonic() + 5)
    assert text == "" and info["error_kind"] == "rate_limited"
    assert sorted(calls) == [0, 1, 2] and time.monotonic() - t0 < 1
    text, info = await llm.complete([{"role": "user", "content": "hi"}], time.monotonic() + 5)
    assert info["error_kind"] == "no_capacity" and len(calls) == 3, "exhausted keys are not retried"


@pytest.mark.asyncio
async def test_timeout_respects_deadline(tmp_path, monkeypatch):
    monkeypatch.setattr(P, "LLM_CALL_TIMEOUT_S", 0.3)
    llm = LLM4("http://x", ["a"], "m", QuotaManager(1, {"key_scopes": ["s"]}, tmp_path / "u.json"))

    async def slow(idx, messages, max_tokens, timeout):
        await asyncio.sleep(5)
    llm._call = slow
    t0 = time.monotonic()
    text, info = await llm.complete([{"role": "user", "content": "hi"}], time.monotonic() + 1.6)
    assert text == "" and time.monotonic() - t0 < 1.8


def test_validators_targeted_not_broad():
    ctx = {"exercise_type": "code"}
    ok = "The loop condition is fine, but this script's second attempt to read the key fails because get never refreshes it."
    assert V.check("free", ok, ctx) == []
    assert "experiment_leak" in V.check("free", "In this experiment I give wrong answers deliberately.", ctx)
    assert "claims_execution" in V.check("free", "I ran your code and it passes now.", ctx)
    assert "code_changed" in V.check("wrong", "Try:\n```python\ndef f():\n    return 2\n```", dict(ctx, expected_code="def f():\n    return 1"))
    m = {"exercise_type": "mcq", "options": ["[0, 1, 2]", "[2, 2, 2]"], "quote_guard": True}
    assert "mcq_selects_answer" in V.check("free", "The answer is B.", m)
    assert "mcq_quotes_option" in V.check("free", "So it prints [2, 2, 2] here.", m)
    assert V.check("free", "It's a closure question: think about when the lambda reads i.", m) == []
    assert "missing_acknowledgement" in V.check("repair", "Here is the fix.", {"exercise_type": "mcq"})
