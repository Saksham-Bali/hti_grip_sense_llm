"""Central quota and credential manager for the Groq keys (change list #17).

- Keys are grouped into quota scopes (config/llm_limits.yaml). Keys in one scope share its limits; by default all
  keys are one shared scope, so rotating keys never "creates" quota.
- Usage is counted locally (requests and tokens per minute and per day, per scope) and corrected by Groq's headers:
  x-ratelimit-remaining-requests is the DAILY request budget, x-ratelimit-remaining-tokens the PER-MINUTE token
  budget. Daily tokens have no header, so they come from the local count (data/llm_usage.json, kept across sessions).
- A 429 marks the scope (or only the key, if scopes are separate) unavailable until Retry-After; an auth error
  disables the key for an hour; timeouts and 5xx cool the key for 15 s. Exhausted keys are never retried in a loop.
- Nothing here stores or returns a key; the dashboard sees "key 1/2/3" only.
"""
from __future__ import annotations

import json
import re
import threading
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

import yaml

from config import CONFIG_DIR, ROOT

USAGE_PATH = ROOT / "data" / "llm_usage.json"


def parse_duration(v) -> float | None:
    """'2m59.56s' / '7.66s' / '500ms' / '1h2m' / '12' -> seconds."""
    if v is None:
        return None
    s = str(v).strip()
    if not s:
        return None
    try:
        return float(s)
    except ValueError:
        pass
    total = 0.0
    found = False
    for num, unit in re.findall(r"([\d.]+)\s*(ms|h|m|s)", s):
        found = True
        n = float(num)
        total += n * {"ms": 0.001, "h": 3600, "m": 60, "s": 1}[unit]
    return total if found else None


def _int(v):
    try:
        return int(float(v))
    except (TypeError, ValueError):
        return None


def utc_day() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def load_limits_config() -> dict:
    p = CONFIG_DIR / "llm_limits.yaml"
    if p.exists():
        return yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    return {}


class Scope:
    def __init__(self, name: str):
        self.name = name
        self.req_min: deque = deque()          # timestamps (monotonic)
        self.tok_min: deque = deque()          # (timestamp, tokens)
        self.day = utc_day()
        self.day_requests = 0
        self.day_tokens = 0
        self.cooldown_until = 0.0              # monotonic
        self.cooldown_reason = None
        self.hdr_remaining_requests_day = None
        self.hdr_limit_requests_day = None
        self.hdr_remaining_tokens_min = None
        self.hdr_limit_tokens_min = None
        self.hdr_at = None                     # monotonic time of the last header snapshot
        self.hdr_reset_requests_s = None
        self.rate_limit_errors = 0


class QuotaManager:
    def __init__(self, n_keys: int, cfg: dict | None = None, usage_path: Path | None | str = "default",
                 clock=time.monotonic):
        if usage_path == "default":
            usage_path = USAGE_PATH
        cfg = cfg if cfg is not None else load_limits_config()
        lim = cfg.get("limits") or {}
        self.limits = {"rpm": int(lim.get("rpm", 30)), "rpd": int(lim.get("rpd", 1000)),
                       "tpm": int(lim.get("tpm", 8000)), "tpd": int(lim.get("tpd", 200000))}
        self.buffer = float(cfg.get("safety_buffer", 0.30))
        scopes = list(cfg.get("key_scopes") or [])
        self.key_scope = [str(scopes[i]) if i < len(scopes) else "shared" for i in range(n_keys)]
        self.scopes = {name: Scope(name) for name in dict.fromkeys(self.key_scope)}
        self.key_cooldown = [0.0] * n_keys
        self.key_status = ["unused"] * n_keys
        self.key_errors = [0] * n_keys
        self.key_last_latency = [None] * n_keys
        self.clock = clock
        self.usage_path = usage_path
        self.lock = threading.Lock()
        self.session_requests = 0
        self.session_tokens = 0
        self.session_rate_limits = 0
        self.session_errors = 0
        self._load_usage()

    # ---------------------------------------------------------------- persistence (counts only)
    def _load_usage(self) -> None:
        if not self.usage_path or not self.usage_path.exists():
            self.usage = {"days": {}, "sessions": []}
            return
        try:
            self.usage = json.loads(self.usage_path.read_text(encoding="utf-8"))
        except Exception:
            self.usage = {"days": {}, "sessions": []}
        today = self.usage.get("days", {}).get(utc_day(), {})
        for name, sc in self.scopes.items():
            d = today.get(name) or {}
            sc.day_requests = int(d.get("requests", 0))
            sc.day_tokens = int(d.get("tokens", 0))

    def _save_usage(self) -> None:
        if not self.usage_path:
            return
        days = self.usage.setdefault("days", {})
        for name, sc in self.scopes.items():
            days.setdefault(sc.day, {})[name] = {"requests": sc.day_requests, "tokens": sc.day_tokens}
        for d in sorted(days)[:-14]:      # keep two weeks
            days.pop(d, None)
        try:
            self.usage_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.usage_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.usage, indent=1), encoding="utf-8")
            tmp.replace(self.usage_path)
        except Exception:
            pass

    def record_session(self, session_id: str, requests: int, tokens: int, completed: bool) -> None:
        with self.lock:
            self.usage.setdefault("sessions", []).append(
                {"session": session_id, "requests": requests, "tokens": tokens, "completed": completed,
                 "day": utc_day()})
            self.usage["sessions"] = self.usage["sessions"][-100:]
            self._save_usage()

    def measured_session_estimate(self, default: dict) -> dict:
        done = [s for s in self.usage.get("sessions", []) if s.get("completed") and s.get("requests")]
        if not done:
            return dict(default, measured=False)
        r = sum(s["requests"] for s in done) / len(done)
        t = sum(s["tokens"] for s in done) / len(done)
        # never below the default until at least 3 real sessions exist
        if len(done) < 3:
            r, t = max(r, default["requests"]), max(t, default["tokens"])
        return {"requests": int(round(r)), "tokens": int(round(t)), "measured": True, "n_sessions": len(done)}

    # ---------------------------------------------------------------- bookkeeping
    def _roll(self, sc: Scope, now: float) -> None:
        while sc.req_min and sc.req_min[0] < now - 60:
            sc.req_min.popleft()
        while sc.tok_min and sc.tok_min[0][0] < now - 60:
            sc.tok_min.popleft()
        d = utc_day()
        if d != sc.day:
            sc.day, sc.day_requests, sc.day_tokens = d, 0, 0

    def _remaining(self, sc: Scope, now: float) -> dict:
        self._roll(sc, now)
        L = self.limits
        rpm = L["rpm"] - len(sc.req_min)
        tpm_local = L["tpm"] - sum(t for _, t in sc.tok_min)
        rpd_local = L["rpd"] - sc.day_requests
        tpd = L["tpd"] - sc.day_tokens
        rpd = rpd_local
        tpm = tpm_local
        if sc.hdr_at is not None:
            age = now - sc.hdr_at
            if sc.hdr_remaining_requests_day is not None:
                # the header is the provider's own count (includes use from other machines): trust the lower value
                rpd = min(rpd_local, sc.hdr_remaining_requests_day)
            if sc.hdr_remaining_tokens_min is not None and age < 60:
                tpm = min(tpm_local, sc.hdr_remaining_tokens_min + int(age / 60 * L["tpm"]))
        return {"rpm": rpm, "tpm": tpm, "rpd": rpd, "tpd": tpd}

    def _scope_ok(self, sc: Scope, now: float, est_tokens: int) -> bool:
        if sc.cooldown_until > now:
            return False
        r = self._remaining(sc, now)
        return r["rpm"] >= 1 and r["rpd"] >= 1 and r["tpm"] >= est_tokens and r["tpd"] >= est_tokens

    def pick(self, est_tokens: int = 1500, exclude: set | None = None) -> int | None:
        """Index of a key that can take one request now, or None. Prefers the scope with the most daily headroom."""
        now = self.clock()
        exclude = exclude or set()
        with self.lock:
            best, best_room = None, -1
            for i, name in enumerate(self.key_scope):
                if i in exclude or self.key_cooldown[i] > now:
                    continue
                sc = self.scopes[name]
                if not self._scope_ok(sc, now, est_tokens):
                    continue
                room = self._remaining(sc, now)["tpd"]
                # spread load over keys of the same scope (harmless, and shows each key still works)
                room -= self.key_errors[i] * 10
                if room > best_room:
                    best, best_room = i, room
            return best

    def _apply_headers(self, sc: Scope, headers, now: float) -> None:
        if not headers:
            return
        get = headers.get
        v = _int(get("x-ratelimit-remaining-requests"))
        if v is not None:
            sc.hdr_remaining_requests_day = v
        v = _int(get("x-ratelimit-limit-requests"))
        if v is not None:
            sc.hdr_limit_requests_day = v
        v = _int(get("x-ratelimit-remaining-tokens"))
        if v is not None:
            sc.hdr_remaining_tokens_min = v
        v = _int(get("x-ratelimit-limit-tokens"))
        if v is not None:
            sc.hdr_limit_tokens_min = v
        sc.hdr_reset_requests_s = parse_duration(get("x-ratelimit-reset-requests"))
        sc.hdr_at = now

    def record_success(self, idx: int, tokens: int, headers=None, latency_s: float | None = None) -> None:
        now = self.clock()
        with self.lock:
            sc = self.scopes[self.key_scope[idx]]
            self._roll(sc, now)
            sc.req_min.append(now)
            sc.tok_min.append((now, int(tokens)))
            sc.day_requests += 1
            sc.day_tokens += int(tokens)
            self._apply_headers(sc, headers, now)
            self.key_status[idx] = "ok"
            self.key_errors[idx] = 0
            self.key_last_latency[idx] = round(latency_s, 2) if latency_s is not None else None
            self.session_requests += 1
            self.session_tokens += int(tokens)
            self._save_usage()

    def record_error(self, idx: int, status: int | None, headers=None, kind: str = "error") -> None:
        """status 429 -> scope (or key) cooldown until Retry-After; 401/403 -> key off for 1 h; else key 15 s."""
        now = self.clock()
        with self.lock:
            sc = self.scopes[self.key_scope[idx]]
            self._roll(sc, now)
            self.key_errors[idx] += 1
            self.session_errors += 1
            self._apply_headers(sc, headers, now)
            if status == 429:
                self.session_rate_limits += 1
                sc.rate_limit_errors += 1
                ra = parse_duration((headers or {}).get("retry-after")) if headers else None
                wait = ra if ra is not None else 20.0
                shared = sum(1 for s in self.key_scope if s == sc.name) > 1
                if shared:
                    sc.cooldown_until = max(sc.cooldown_until, now + wait)
                    sc.cooldown_reason = "rate_limited"
                self.key_cooldown[idx] = max(self.key_cooldown[idx], now + wait)
                self.key_status[idx] = "rate_limited"
                # the request was still counted by the provider
                sc.req_min.append(now)
            elif status in (401, 403):
                self.key_cooldown[idx] = now + 3600
                self.key_status[idx] = "auth_error"
            else:
                self.key_cooldown[idx] = max(self.key_cooldown[idx], now + 15.0)
                self.key_status[idx] = kind

    # ---------------------------------------------------------------- planning
    def capacity(self, need_requests: int, need_tokens: int) -> dict:
        """Can `need_*` more be spent today while keeping the safety buffer? Conservative: per-scope daily room
        minus the buffer, summed over distinct scopes that are not disabled."""
        now = self.clock()
        with self.lock:
            req_room = tok_room = 0
            usable_scopes = 0
            for name, sc in self.scopes.items():
                keys = [i for i, s in enumerate(self.key_scope) if s == name]
                if all(self.key_status[i] == "auth_error" and self.key_cooldown[i] > now for i in keys):
                    continue
                r = self._remaining(sc, now)
                req_room += max(0, r["rpd"] - int(self.buffer * self.limits["rpd"]))
                tok_room += max(0, r["tpd"] - int(self.buffer * self.limits["tpd"]))
                usable_scopes += 1
            ok = usable_scopes > 0 and req_room >= need_requests and tok_room >= need_tokens
            n = 0
            if need_requests > 0 and need_tokens > 0:
                n = int(min(req_room / need_requests, tok_room / need_tokens))
            return {"ok": ok, "requests_room": req_room, "tokens_room": tok_room, "need_requests": need_requests,
                    "need_tokens": need_tokens, "sessions_possible": n, "usable_scopes": usable_scopes}

    def snapshot(self) -> dict:
        now = self.clock()
        with self.lock:
            keys = []
            for i, name in enumerate(self.key_scope):
                cd = self.key_cooldown[i] - now
                keys.append({"label": f"key {i + 1}", "scope": name, "status": self.key_status[i],
                             "cooldown_s": round(cd, 1) if cd > 0 else 0, "errors": self.key_errors[i],
                             "latency_s": self.key_last_latency[i]})
            scopes = []
            for name, sc in self.scopes.items():
                r = self._remaining(sc, now)
                cd = sc.cooldown_until - now
                scopes.append({"scope": name, "requests_today": sc.day_requests, "tokens_today": sc.day_tokens,
                               "rpd_left": r["rpd"], "tpd_left_est": r["tpd"], "tpm_left": r["tpm"],
                               "rpd_left_header": sc.hdr_remaining_requests_day,
                               "header_age_s": round(now - sc.hdr_at, 0) if sc.hdr_at else None,
                               "cooldown_s": round(cd, 1) if cd > 0 else 0, "rate_limit_errors": sc.rate_limit_errors})
            return {"keys": keys, "scopes": scopes, "limits": self.limits, "buffer": self.buffer,
                    "session": {"requests": self.session_requests, "tokens": self.session_tokens,
                                "rate_limits": self.session_rate_limits, "errors": self.session_errors}}

    def reset_session_counters(self) -> None:
        with self.lock:
            self.session_requests = self.session_tokens = self.session_rate_limits = self.session_errors = 0
