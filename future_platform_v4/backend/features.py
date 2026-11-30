"""Live signals, rolling baseline and the sensor rule (spec 6.5).

Module-level singleton API (used by main.py):
    start_session(), set_collecting(flag), reset_counters(), add_interaction(data, lsl_ts), add_message(text),
    compute() -> dict, start_readers(), stop_readers()
"""
from __future__ import annotations

import difflib
import math
import threading
import time
from collections import deque

import numpy as np
import pylsl

import protocol
from config import sensors_config

SIGNALS = ("typing", "mouse", "gaze", "hr")
Z_FLOORS = {"typing": 1.0, "mouse": 40.0, "gaze": 1.0, "hr": 2.0}
BASELINE_KEEP = 600
STALE_S = 5.0


def _feat_cfg() -> dict:
    f = sensors_config().get("features") or {}
    return {
        "window_s": float(f.get("window_s", 20)),
        "update_s": float(f.get("update_s", 2)),
        "z_threshold": float(f.get("z_threshold", 1.5)),
        "min_signals": int(f.get("min_signals", 2)),
    }


def _channel_index(sdef: dict, key: str, labels: list[str] | None, default: int = 0) -> int | None:
    """A channel given in sensors.yaml as an index or a label. None if given as "" (no such channel)."""
    v = sdef.get(key, default)
    if v is None or v == "":
        return None
    if isinstance(v, int):
        return v
    s = str(v)
    if s.isdigit():
        return int(s)
    for lst in (labels or [], sdef.get("channels") or []):
        if s in lst:
            return list(lst).index(s)
    return default  # SPEC-GAP: unknown label -> fall back to the default channel


# ---------------------------------------------------------------------------------------------------------------
class SensorReader(threading.Thread):
    """Reads one sensor stream (ecg or gaze); keeps the last window_s + 5 s of samples."""

    def __init__(self, key: str):
        super().__init__(daemon=True, name=f"feat-{key}")
        self.key = key
        self.stop_ev = threading.Event()
        self.lock = threading.Lock()
        self.buf: deque = deque()          # (ts, sample list)
        self.info = None
        self.labels: list[str] = []
        self.name_ = None
        self.type_ = None
        self.source = None
        self.nominal_hz = 0.0
        self.samples_total = 0
        self.last_rx_local = None          # pylsl.local_clock() of last received chunk
        self.connected = False

    def sdef(self) -> dict:
        return (sensors_config().get("streams") or {}).get(self.key) or {}

    def run(self) -> None:
        import lsl_util
        while not self.stop_ev.is_set():
            sdef = self.sdef()
            self.type_ = sdef.get("type", self.key)
            info = lsl_util.resolve(self.type_, sdef.get("name") or None, timeout=1.0)
            if info is None:
                self.connected = False
                continue
            try:
                inlet = lsl_util.open_inlet(info, max_buflen=30)
            except Exception:
                time.sleep(1.0)
                continue
            self.info = info
            self.name_ = info.name()
            self.nominal_hz = info.nominal_srate() or float(sdef.get("rate_hz") or 0)
            self.labels = lsl_util.channel_labels(info)
            self.source = lsl_util.stream_source(info)
            self.connected = True
            got_any = pylsl.local_clock()
            while not self.stop_ev.is_set():
                try:
                    chunk, ts = inlet.pull_chunk(timeout=0.2, max_samples=2048)
                except Exception:
                    break
                now = pylsl.local_clock()
                if ts:
                    got_any = now
                    self.last_rx_local = now
                    keep = _feat_cfg()["window_s"] + 5.0
                    with self.lock:
                        for s, t in zip(chunk, ts):
                            self.buf.append((t, s))
                        self.samples_total += len(ts)
                        cut = ts[-1] - keep
                        while self.buf and self.buf[0][0] < cut:
                            self.buf.popleft()
                elif now - got_any > STALE_S:
                    break  # no sample for 5 s: reconnect
            self.connected = False
            try:
                inlet.close_stream()
            except Exception:
                pass

    def window(self, seconds: float, now: float | None = None) -> tuple[np.ndarray, np.ndarray]:
        """(timestamps, samples) of the last `seconds` (relative to the newest sample)."""
        with self.lock:
            if not self.buf:
                return np.zeros(0), np.zeros((0, 0))
            items = list(self.buf)
        ts = np.array([t for t, _ in items], dtype=float)
        xs = np.array([s for _, s in items], dtype=float)
        ref = ts[-1]
        m = ts >= ref - seconds
        return ts[m], xs[m]

    def seconds_since_last(self) -> float | None:
        if self.last_rx_local is None:
            return None
        return pylsl.local_clock() - self.last_rx_local

    def live(self) -> bool:
        s = self.seconds_since_last()
        return self.connected and s is not None and s < STALE_S

    def measured_rate(self) -> float | None:
        ts, _ = self.window(5.0)
        if len(ts) < 2 or ts[-1] - ts[0] <= 0:
            return None
        return (len(ts) - 1) / (ts[-1] - ts[0])

    def status(self) -> dict:
        sdef = self.sdef()
        ssl = self.seconds_since_last()
        rate = self.measured_rate() if self.live() else None
        return {
            "key": self.key,
            "name": self.name_ or sdef.get("name") or None,
            "type": self.type_ or sdef.get("type"),
            "source": self.source if self.source else None,
            "live": self.live(),
            "rate_hz": round(rate, 1) if rate else None,
            "nominal_hz": self.nominal_hz or sdef.get("rate_hz"),
            "samples_total": self.samples_total,
            "seconds_since_last": round(ssl, 1) if ssl is not None else None,
        }


# ---------------------------------------------------------------------------------------------------------------
class FeatureEngine:
    def __init__(self):
        self.lock = threading.Lock()
        self.readers: dict[str, SensorReader] = {}
        self.start_session()

    # -- lifecycle
    def start_readers(self) -> None:
        for key in ("ecg", "gaze"):
            if key not in self.readers or not self.readers[key].is_alive():
                r = SensorReader(key)
                r.start()
                self.readers[key] = r

    def stop_readers(self) -> None:
        for r in self.readers.values():
            r.stop_ev.set()

    def start_session(self) -> None:
        with self.lock:
            self.session_t0 = pylsl.local_clock()
            self.keydowns: deque = deque()     # ts
            self.deletions: deque = deque()    # ts
            self.mouse: deque = deque()        # (ts, x, y)
            self.rewrites: deque = deque()     # ts
            self.prev_msg: str | None = None
            self.baseline = {s: deque(maxlen=BASELINE_KEEP) for s in SIGNALS}
            self.rule_hist: deque = deque(maxlen=50)
            self.collecting = False
            self._reset_counters_locked()

    def _reset_counters_locked(self) -> None:
        self.counters = {"deletions": 0, "runs": 0, "pastes": 0, "apply_clicks": 0, "messages_sent": 0,
                         "thumbs_up": 0, "thumbs_down": 0}
        self.keydowns_phase: deque = deque()

    def reset_counters(self) -> None:
        with self.lock:
            self._reset_counters_locked()

    def set_collecting(self, flag: bool) -> None:
        self.collecting = bool(flag)

    # -- inputs
    def add_interaction(self, data: dict, lsl_ts: float | None = None) -> None:
        t = lsl_ts if lsl_ts is not None else pylsl.local_clock()
        ev = data.get("event")
        with self.lock:
            if ev == "keydown":
                self.keydowns.append(t)
                self.keydowns_phase.append(t)
                if data.get("category") == "delete":
                    self.deletions.append(t)
                    self.counters["deletions"] += 1
            elif ev == "mouse_move":
                try:
                    self.mouse.append((t, float(data.get("x")), float(data.get("y"))))
                except (TypeError, ValueError):
                    pass
            elif ev == "run":
                self.counters["runs"] += 1
            elif ev == "paste":
                self.counters["pastes"] += 1
            elif ev == "apply_click":
                self.counters["apply_clicks"] += 1
            elif ev == "chat_sent":
                self.counters["messages_sent"] += 1
            elif ev == "feedback":
                if data.get("value") == "up":
                    self.counters["thumbs_up"] += 1
                elif data.get("value") == "down":
                    self.counters["thumbs_down"] += 1

    def add_message(self, text: str, lsl_ts: float | None = None) -> None:
        t = lsl_ts if lsl_ts is not None else pylsl.local_clock()
        cur = (text or "").lower().strip()
        with self.lock:
            if self.prev_msg is not None:
                if difflib.SequenceMatcher(None, self.prev_msg, cur).ratio() > 0.6:
                    self.rewrites.append(t)
            self.prev_msg = cur

    # -- signals
    @staticmethod
    def _prune(dq: deque, cut: float, key=lambda x: x) -> None:
        while dq and key(dq[0]) < cut:
            dq.popleft()

    def _typing(self, now: float, win: float) -> float:
        cut = now - win
        dels = [t for t in self.deletions if t >= cut]
        bursts = 0
        i = 0
        # SPEC-GAP: a burst = a run of >= 3 deletions that all fall within 2 s of the run's first deletion;
        # the next run starts after it (greedy, non-overlapping).
        while i < len(dels):
            j = i
            while j + 1 < len(dels) and dels[j + 1] - dels[i] <= 2.0:
                j += 1
            n = j - i + 1
            if n >= 3:
                bursts += 1
                i = j + 1
            else:
                i += 1
        rewrites = sum(1 for t in self.rewrites if t >= cut)
        return float(len(dels) + 3 * bursts + 5 * rewrites)

    def _mouse(self, now: float, win: float) -> float:
        pts = [(x, y) for t, x, y in self.mouse if t >= now - win]
        if len(pts) < 2:
            return 0.0
        a = np.array(pts)
        return float(np.sum(np.hypot(np.diff(a[:, 0]), np.diff(a[:, 1])))) / win

    def _gaze_sides(self, seconds: float):
        """(sides array of 0=code / 1=chat for on-screen samples, n_onscreen, n_total, n_valid) over the last `seconds`.
        FIX2-C1: a valid sample below the screen (looking at the keyboard) no longer counts as code or chat."""
        r = self.readers.get("gaze")
        if r is None or not r.live():
            return None
        ts, xs = r.window(seconds)
        if len(ts) == 0:
            return None
        sdef = r.sdef()
        scr = sensors_config().get("screen") or {}
        width = float(scr.get("width_px", 1920))
        height = float(scr.get("height_px", 1080))
        frac = float(scr.get("editor_fraction", 0.55))
        xi = _channel_index(sdef, "x_channel", r.labels, 0)
        yi = _channel_index(sdef, "y_channel", r.labels, 1)
        vi = _channel_index(sdef, "valid_channel", r.labels, None) if sdef.get("valid_channel", "") != "" else None
        if xi is None or xi >= xs.shape[1]:
            return None
        x = xs[:, xi].astype(float)
        if str(sdef.get("coords", "pixels")).lower().startswith("norm"):
            x = x * width
        valid = ~np.isnan(x)
        if vi is not None and vi < xs.shape[1]:
            v = xs[:, vi].astype(float)
            valid &= ~np.isnan(v) & (v >= 0.5)
        n_valid = int(valid.sum())
        on = valid & (x >= 0) & (x <= width)
        if yi is not None and yi < xs.shape[1]:
            y = xs[:, yi].astype(float)
            if str(sdef.get("coords", "pixels")).lower().startswith("norm"):
                y = y * height
            on &= ~np.isnan(y) & (y >= 0) & (y <= height)
        sides = (x[on] >= width * frac).astype(int)
        return sides, int(on.sum()), len(x), n_valid

    def _gaze(self, win: float) -> float | None:
        g = self._gaze_sides(win)
        if g is None:
            return None
        sides = g[0]
        if len(sides) < 2:
            return 0.0
        return float(np.sum(sides[1:] != sides[:-1]))

    def _hr(self, win: float) -> float | None:
        r = self.readers.get("ecg")
        if r is None or not r.live():
            return None
        sdef = r.sdef()
        ts, xs = r.window(win)
        if len(ts) == 0:
            return None
        mode = str(sdef.get("mode", "raw")).lower()
        if mode == "hr":
            ci = _channel_index(sdef, "hr_channel", r.labels, 0) or 0
            v = xs[:, min(ci, xs.shape[1] - 1)]
            v = v[(v >= 30) & (v <= 220)]
            return float(np.mean(v)) if len(v) else None
        ci = _channel_index(sdef, "ecg_channel", r.labels, 0) or 0
        if ts[-1] - ts[0] < 8.0:
            return None
        sig = xs[:, min(ci, xs.shape[1] - 1)].astype(float)
        sig = sig[~np.isnan(sig)]
        fs = r.nominal_hz or (len(ts) - 1) / (ts[-1] - ts[0])
        if fs < 60 or len(sig) < fs * 8:
            return None
        from scipy.signal import butter, filtfilt, find_peaks
        hi = min(25.0, fs / 2 * 0.9)
        b, a = butter(2, [5, hi], btype="band", fs=fs)
        try:
            x = np.abs(filtfilt(b, a, sig))
        except ValueError:
            return None
        peaks, _ = find_peaks(x, distance=max(1, int(0.3 * fs)), height=0.4 * np.percentile(x, 98))
        if len(peaks) < 2:
            return None
        ibi = np.diff(peaks) / fs
        ok = ibi[(ibi >= 0.33) & (ibi <= 1.5)]
        if len(ok) < 8 or (len(ibi) - len(ok)) > 0.3 * len(ibi):
            return None
        return float(60.0 / np.median(ok))

    def _ecg_wave(self) -> list[float]:
        r = self.readers.get("ecg")
        if r is None or not r.live():
            return []
        sdef = r.sdef()
        ts, xs = r.window(5.0)
        if len(ts) == 0:
            return []
        if str(sdef.get("mode", "raw")).lower() == "hr":
            ci = _channel_index(sdef, "hr_channel", r.labels, 0) or 0
        else:
            ci = _channel_index(sdef, "ecg_channel", r.labels, 0) or 0
        v = xs[:, min(ci, xs.shape[1] - 1)]
        fs = r.nominal_hz or 50
        step = max(1, int(round(fs / 50.0)))
        out = v[::step]
        return [None if math.isnan(float(a)) else round(float(a), 4) for a in out]

    # -- the update
    def compute(self) -> dict:
        cfg = _feat_cfg()
        win = cfg["window_s"]
        now = pylsl.local_clock()
        with self.lock:
            cut = now - max(win, 60.0) - 5
            self._prune(self.keydowns, cut)
            self._prune(self.keydowns_phase, now - 60.0)
            self._prune(self.deletions, cut)
            self._prune(self.rewrites, cut)
            self._prune(self.mouse, now - win - 1, key=lambda p: p[0])
            values = {
                "typing": self._typing(now, win),
                "mouse": self._mouse(now, win),
            }
            kpm = len(self.keydowns_phase)
            counters = dict(self.counters, keys_per_min=kpm)
        values["gaze"] = self._gaze(win)
        values["hr"] = self._hr(win)

        signals = {}
        high = 0
        with self.lock:
            for s in SIGNALS:
                v = values.get(s)
                z = None
                bl = self.baseline[s]
                if v is not None and len(bl) >= protocol.BASELINE_MIN_SAMPLES:
                    arr = np.array(bl, dtype=float)
                    sd = max(float(np.std(arr)), Z_FLOORS[s])
                    z = (v - float(np.mean(arr))) / sd
                    if z > cfg["z_threshold"]:
                        high += 1
                signals[s] = {"value": None if v is None else round(float(v), 3),
                              "z": None if z is None else round(float(z), 3),
                              "baseline_n": len(bl)}
                if self.collecting and v is not None:
                    bl.append(float(v))
            # SPEC-GAP: z-scores and the rule are computed on every update (also during episodes, which is when the
            # rule matters); only the baseline collection is paused by set_collecting(False).
            rule_now = high >= cfg["min_signals"]
            self.rule_hist.append(rule_now)
            n = int(protocol.SENSOR_CONSECUTIVE)
            rule = len(self.rule_hist) >= n and all(list(self.rule_hist)[-n:])
            calibrating = not any(signals[s]["z"] is not None for s in SIGNALS)

        g1 = self._gaze_sides(1.0)
        gaze_side = None
        if g1 is not None and len(g1[0]):
            gaze_side = "chat" if float(np.median(g1[0])) >= 0.5 else "code"
        g10 = self._gaze_sides(10.0)
        gaze_valid_pct = round(100.0 * g10[3] / g10[2], 1) if g10 and g10[2] else None
        gaze_onscreen_pct = round(100.0 * g10[1] / g10[2], 1) if g10 and g10[2] else None   # FIX2-C1
        gaze_rate_hz = round(g10[2] / 10.0, 1) if g10 else None

        return {
            "t": now,
            "elapsed_s": round(now - self.session_t0, 1),
            "calibrating": calibrating,
            "collecting": self.collecting,
            "signals": signals,
            "high_signals": high,
            "rule": rule,
            "z_threshold": cfg["z_threshold"],
            "min_signals": cfg["min_signals"],
            "streams": [self.readers[k].status() for k in ("ecg", "gaze") if k in self.readers],
            "counters": counters,
            "ecg_wave": self._ecg_wave(),
            "gaze_side": gaze_side,
            "gaze_valid_pct": gaze_valid_pct,
            "gaze_onscreen_pct": gaze_onscreen_pct,
            "gaze_rate_hz": gaze_rate_hz,
        }


ENGINE = FeatureEngine()

start_session = ENGINE.start_session
set_collecting = ENGINE.set_collecting
reset_counters = ENGINE.reset_counters
add_interaction = ENGINE.add_interaction
add_message = ENGINE.add_message
compute = ENGINE.compute
start_readers = ENGINE.start_readers
stop_readers = ENGINE.stop_readers
