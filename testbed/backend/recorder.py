"""Per-session storage (spec 6.6). Every file is flushed as it is written."""
from __future__ import annotations

import csv
import json
import math
import threading
import time
from datetime import datetime
from pathlib import Path

import pylsl

import protocol
from config import DATA_DIR, stream_defs

SIGNALS = ("typing", "mouse", "gaze", "hr")


def _jsonable(o):
    if isinstance(o, set):
        return sorted(o)
    if isinstance(o, float) and (math.isnan(o) or math.isinf(o)):
        return None
    if hasattr(o, "item"):
        return o.item()
    return str(o)


def dumps(obj) -> str:
    return json.dumps(obj, default=_jsonable, ensure_ascii=False)


class StreamRecorder(threading.Thread):
    """Records one LSL stream to <name>.csv. Waits until the stream appears; reconnects if it goes away."""

    def __init__(self, key: str, sdef: dict, path_dir: Path, stop: threading.Event):
        super().__init__(daemon=True, name=f"rec-{key}")
        self.key = key
        self.sdef = sdef
        self.dir = path_dir
        self.stop_ev = stop
        self.name_ = sdef.get("name") or ""
        self.type_ = sdef.get("type") or key
        self.samples = 0
        self.first_ts = None
        self.last_ts = None
        self.nominal_hz = 0.0
        self.source = sdef.get("source")
        self.stream_name = self.name_ or None
        self.file = None
        self.writer = None
        self.lock = threading.Lock()

    def _open_file(self, info) -> None:
        import lsl_util
        fname = (info.name() or self.name_ or self.key).replace("/", "_").replace("\\", "_")
        path = self.dir / f"{fname}.csv"
        new = not path.exists()
        self.file = open(path, "a", newline="", encoding="utf-8")
        self.writer = csv.writer(self.file)
        if new:
            if info.channel_format() == pylsl.cf_string:
                header = ["lsl_timestamp", "json"]
            else:
                labels = lsl_util.channel_labels(info)
                header = ["lsl_timestamp"] + labels
            self.writer.writerow(header)
            self.file.flush()

    def run(self) -> None:
        import lsl_util
        while not self.stop_ev.is_set():
            info = lsl_util.resolve(self.type_, self.name_ or None, timeout=1.0)
            if info is None:
                continue
            self.stream_name = info.name()
            self.nominal_hz = info.nominal_srate()
            self.source = lsl_util.stream_source(info, default=self.sdef.get("source"))
            # FIX2-A1: raw timestamps only. proc_dejitter assumes the nominal rate; when the Gazepoint dropped to
            # 23-35 Hz (20 Nov pilot) it squeezed the stored timestamps by up to 39 s. Bridges already stamp device time.
            proc = pylsl.proc_clocksync
            try:
                inlet = pylsl.StreamInlet(info, max_buflen=60, processing_flags=proc)
                inlet.open_stream(timeout=5.0)
            except Exception:
                time.sleep(1.0)
                continue
            if self.file is None:
                self._open_file(info)
            is_str = info.channel_format() == pylsl.cf_string
            last_rx = time.monotonic()
            while not self.stop_ev.is_set():
                try:
                    chunk, ts = inlet.pull_chunk(timeout=0.5, max_samples=1024)
                except Exception:
                    break
                if ts:
                    last_rx = time.monotonic()
                    with self.lock:
                        for s, t in zip(chunk, ts):
                            if is_str:
                                self.writer.writerow([f"{t:.6f}", s[0]])
                            else:
                                self.writer.writerow([f"{t:.6f}"] + [repr(float(v)) for v in s])
                        self.file.flush()
                        if self.first_ts is None:
                            self.first_ts = ts[0]
                        self.last_ts = ts[-1]
                        self.samples += len(ts)
                elif self.nominal_hz > 0 and time.monotonic() - last_rx > 5.0:
                    break  # regular stream silent: resolve again (device restarted)
            try:
                inlet.close_stream()
            except Exception:
                pass
        if self.file:
            with self.lock:
                self.file.flush()
                self.file.close()

    def summary(self) -> dict:
        dur = (self.last_ts - self.first_ts) if (self.first_ts is not None and self.last_ts is not None) else 0
        return {
            "stream": self.stream_name or self.name_ or self.key,
            "key": self.key,
            "type": self.type_,
            "source": self.source,
            "nominal_hz": self.nominal_hz,
            "samples": self.samples,
            "first_ts": self.first_ts,
            "last_ts": self.last_ts,
            # REVIEW B4: no rate for irregular (event) streams
            "measured_hz": (round((self.samples - 1) / dur, 3)
                            if self.nominal_hz and dur > 0 and self.samples > 1 else None),
        }


class SessionRecorder:
    def __init__(self, participant_id: str, assignment: dict, model: str, record_streams: bool = True):
        self.participant_id = participant_id
        self.assignment = assignment
        self.model = model
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.dir = DATA_DIR / f"{participant_id}_{stamp}"
        n = 1
        while self.dir.exists():
            n += 1
            self.dir = DATA_DIR / f"{participant_id}_{stamp}_{n}"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.started = datetime.now().isoformat(timespec="seconds")
        self.started_lsl = pylsl.local_clock()
        self.started_unix = time.time()
        self._lock = threading.Lock()
        self._events = open(self.dir / "events.jsonl", "a", encoding="utf-8")
        self._code = open(self.dir / "code_snapshots.jsonl", "a", encoding="utf-8")
        # PILOT FIX 18 Nov: chat saved line by line as it happens (transcript.json is only written at the end)
        self._chat = open(self.dir / "chat.jsonl", "a", encoding="utf-8")
        self._feat = open(self.dir / "features.csv", "a", newline="", encoding="utf-8")
        self._feat_w = csv.writer(self._feat)
        header = ["lsl_timestamp", "phase", "in_episode", "calibrating", "rule"]
        for s in SIGNALS:
            header += [f"{s}_value", f"{s}_z"]
        self._feat_w.writerow(header)
        self._feat.flush()
        self._stop = threading.Event()
        self.stream_recorders: list[StreamRecorder] = []
        if record_streams:
            for key, sdef in stream_defs().items():
                r = StreamRecorder(key, sdef or {}, self.dir, self._stop)
                r.start()
                self.stream_recorders.append(r)
        self.closed = False
        self.write_meta(finished=False)

    def wait_connected(self, keys=("markers", "interaction"), timeout: float = 4.0) -> bool:
        """Block until the recorders for these streams are connected (so the first markers land in their CSV)."""
        end = time.monotonic() + timeout
        want = [r for r in self.stream_recorders if r.key in keys]
        while time.monotonic() < end:
            if all(r.file is not None for r in want):
                time.sleep(0.2)
                return True
            time.sleep(0.05)
        return False

    # -- writers
    def write_event(self, obj: dict) -> None:
        if self.closed:
            return
        with self._lock:
            self._events.write(dumps(obj) + "\n")
            self._events.flush()

    def write_chat(self, entry: dict) -> None:
        if self.closed:
            return
        rec = {**entry, "unix_time": time.time()}
        with self._lock:
            self._chat.write(dumps(rec) + "\n")
            self._chat.flush()

    def write_code(self, lsl_timestamp: float, task_id: str, results, code: str, **extra) -> None:
        if self.closed:
            return
        rec = {"lsl_timestamp": lsl_timestamp, "unix_time": time.time(), "task": task_id, "results": results,
               "code": code, **extra}
        with self._lock:
            self._code.write(dumps(rec) + "\n")
            self._code.flush()

    def write_features(self, feat: dict, phase: str, in_episode: bool) -> None:
        if self.closed:
            return
        row = [f"{feat.get('t', pylsl.local_clock()):.6f}", phase, int(bool(in_episode)),
               int(bool(feat.get("calibrating"))), int(bool(feat.get("rule")))]
        sig = feat.get("signals") or {}
        for s in SIGNALS:
            d = sig.get(s) or {}
            v, z = d.get("value"), d.get("z")
            row += ["" if v is None else round(float(v), 4), "" if z is None else round(float(z), 4)]
        with self._lock:
            self._feat_w.writerow(row)
            self._feat.flush()

    def write_transcript(self, chat_history: list) -> None:
        with open(self.dir / "transcript.json", "w", encoding="utf-8") as f:
            f.write(json.dumps(chat_history, default=_jsonable, ensure_ascii=False, indent=2))

    def write_meta(self, finished: bool, extra: dict | None = None) -> None:
        streams = [r.summary() for r in self.stream_recorders]
        a = self.assignment
        meta = {
            "participant_id": self.participant_id,
            "cell": a.get("cell"),
            "tasks": a.get("tasks"),
            "repair": {k: sorted(v) for k, v in (a.get("repair") or {}).items()},
            "llm_model": self.model,
            "started": self.started,
            "started_lsl": self.started_lsl,
            "started_unix": self.started_unix,  # SPEC-GAP: meta also has `streams` (list), `ended`, `ended_lsl`, `end_reason`, `episodes`
            "protocol_version": protocol.PROTOCOL_VERSION,
            "streams": streams,
            "simulated_streams": sorted(s["stream"] for s in streams if s.get("source") == "simulated"),
            "finished": finished,
        }
        if extra:
            meta.update(extra)
        tmp = self.dir / "session_meta.json.tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(json.dumps(meta, default=_jsonable, ensure_ascii=False, indent=2))
        tmp.replace(self.dir / "session_meta.json")

    def close(self, chat_history: list, extra: dict | None = None) -> None:
        if self.closed:
            return
        self.write_transcript(chat_history)
        # give the stream recorders a moment to pull the last chunks (e.g. the session_end marker)
        time.sleep(1.0)
        self._stop.set()
        for r in self.stream_recorders:
            r.join(timeout=3.0)
        extra = dict(extra or {})
        extra["ended"] = datetime.now().isoformat(timespec="seconds")
        extra["ended_lsl"] = pylsl.local_clock()
        self.write_meta(finished=True, extra=extra)
        with self._lock:
            self.closed = True
            for f in (self._events, self._code, self._feat, self._chat):
                try:
                    f.flush()
                    f.close()
                except Exception:
                    pass
