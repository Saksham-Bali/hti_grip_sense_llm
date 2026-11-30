"""Simulated ECG and gaze LSL streams (spec 6.8).

    python mock_sensors.py [--no-ecg] [--no-gaze]

Both streams carry <source>simulated</source> in their description. Heart rate 72 bpm, 82 bpm while the simulated
participant "reacts" to a failure; gaze alternates between the code and chat halves every 2.5-5 s (0.6-1.4 s while
reacting). Episode state comes from the GripSense-Markers stream. PILOT FIX 18 Nov: the reaction starts only at the
2nd wrong reply and only in REACT_SHARE of the episodes (decided at failure_onset), so demos show sensor, turn-cap and
other triggers instead of a sensor trigger every time; episode_closed / episode_aborted / session_end end it. Sample counts follow the clock, not sleep(). A stream already on the network is not duplicated.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
try:  # Windows consoles/log files are not UTF-8 by default
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

import numpy as np  # noqa: E402
import pylsl  # noqa: E402

import lsl_util  # noqa: E402
from config import sensors_config  # noqa: E402

ECG_HZ = 250
GAZE_HZ = 60
GAZE_LABELS = ["x_px", "y_px", "pupil_l_mm", "pupil_r_mm", "valid"]

episode_open = threading.Event()
stop = threading.Event()
REACT_SHARE = 0.6        # share of failure episodes in which the simulated participant shows a reaction
REACT_FROM_TURN = 2      # the reaction starts at this wrong reply


def marker_listener() -> None:
    sdef = (sensors_config().get("streams") or {}).get("markers") or {}
    while not stop.is_set():
        info = lsl_util.resolve(sdef.get("type", "Markers"), sdef.get("name") or None, timeout=2.0)
        if info is None:
            continue
        try:
            inlet = pylsl.StreamInlet(info, max_buflen=30)
            inlet.open_stream(timeout=5.0)
        except Exception:
            time.sleep(1)
            continue
        print(f"[mock] listening to markers from {info.name()}", flush=True)
        react = False
        rng = np.random.default_rng()
        while not stop.is_set():
            try:
                s, _ = inlet.pull_sample(timeout=1.0)
            except Exception:
                break
            if s is None:
                continue
            try:
                m = json.loads(s[0])
                ev = m.get("event")
            except Exception:
                continue
            if ev == "failure_onset":
                react = bool(rng.random() < REACT_SHARE)
                print(f"[mock] failure {m.get('episode')}: simulated reaction {'yes' if react else 'no'}", flush=True)
            elif ev == "failure_turn" and react and int(m.get("turn") or 0) >= REACT_FROM_TURN:
                if not episode_open.is_set():
                    print("[mock] episode open: HR 82 bpm, fast gaze switching", flush=True)
                episode_open.set()
            elif ev in ("episode_closed", "episode_aborted", "session_end"):
                if episode_open.is_set():
                    print("[mock] episode closed: HR 72 bpm", flush=True)
                episode_open.clear()


def already_on_network(type_: str) -> bool:
    return lsl_util.resolve(type_, None, timeout=1.5) is not None


def make_ecg_outlet():
    info = pylsl.StreamInfo("GripSense-ECG", "ECG", 1, ECG_HZ, pylsl.cf_float32, "gripsense-mock-ecg")
    d = info.desc()
    d.append_child_value("source", "simulated")
    ch = d.append_child("channels").append_child("channel")
    ch.append_child_value("label", "ECG")
    ch.append_child_value("unit", "mV")
    ch.append_child_value("type", "ECG")
    return pylsl.StreamOutlet(info, chunk_size=0, max_buffered=60)


def make_gaze_outlet():
    info = pylsl.StreamInfo("GripSense-Gaze", "Gaze", len(GAZE_LABELS), GAZE_HZ, pylsl.cf_float32, "gripsense-mock-gaze")
    d = info.desc()
    d.append_child_value("source", "simulated")
    chans = d.append_child("channels")
    for lab in GAZE_LABELS:
        chans.append_child("channel").append_child_value("label", lab)
    return pylsl.StreamOutlet(info, chunk_size=0, max_buffered=60)


class EcgSim:
    def __init__(self, rng):
        self.rng = rng
        self.next_beat = pylsl.local_clock() + 0.5
        self.beats: list[float] = []

    def sample(self, t: float) -> float:
        while self.next_beat < t + 0.1:
            self.beats.append(self.next_beat)
            bpm = 82.0 if episode_open.is_set() else 72.0
            self.next_beat += (60.0 / bpm) * (1 + self.rng.normal(0, 0.015))
        self.beats = [b for b in self.beats if b > t - 0.1]
        v = self.rng.normal(0, 0.03)
        for b in self.beats:
            v += math.exp(-((t - b) ** 2) / (2 * 0.012 ** 2))
        return v


# SPEC-GAP: simulated gaze = fixations at random points of the current half (plus 8 px noise, small saccades every
# 0.2-0.5 s), 2% invalid samples (valid=0, NaN); screen height assumed 16:9 of screen.width_px.
class GazeSim:
    def __init__(self, rng):
        self.rng = rng
        scr = sensors_config().get("screen") or {}
        self.width = float(scr.get("width_px", 1920))
        self.frac = float(scr.get("editor_fraction", 0.55))
        self.height = self.width * 9 / 16
        self.side = 0
        self.next_switch = pylsl.local_clock() + 3.0
        self.fx, self.fy = self._fixation()
        self.next_fix = 0.0

    def _fixation(self):
        if self.side == 0:
            x = self.rng.uniform(0.05, self.frac - 0.05) * self.width
        else:
            x = self.rng.uniform(self.frac + 0.05, 0.97) * self.width
        return x, self.rng.uniform(0.1, 0.9) * self.height

    def sample(self, t: float) -> list[float]:
        if t >= self.next_switch:
            self.side = 1 - self.side
            lo, hi = (0.6, 1.4) if episode_open.is_set() else (2.5, 5.0)
            self.next_switch = t + self.rng.uniform(lo, hi)
            self.fx, self.fy = self._fixation()
        elif t >= self.next_fix:
            # small saccades within the same side
            self.next_fix = t + self.rng.uniform(0.2, 0.5)
            nx, ny = self._fixation()
            self.fx, self.fy = 0.6 * self.fx + 0.4 * nx, 0.6 * self.fy + 0.4 * ny
        if self.rng.random() < 0.02:
            return [float("nan"), float("nan"), float("nan"), float("nan"), 0.0]
        x = self.fx + self.rng.normal(0, 8)
        y = self.fy + self.rng.normal(0, 8)
        p = 3.4 + (0.3 if episode_open.is_set() else 0.0) + self.rng.normal(0, 0.05)
        return [x, y, p, p + self.rng.normal(0, 0.03), 1.0]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-ecg", action="store_true")
    ap.add_argument("--no-gaze", action="store_true")
    args = ap.parse_args()
    rng = np.random.default_rng()

    ecg_out = gaze_out = None
    if not args.no_ecg:
        if already_on_network("ECG"):
            print("[mock] an ECG stream is already on the network; not starting a simulated one", flush=True)
        else:
            ecg_out = make_ecg_outlet()
            print("[mock] GripSense-ECG (simulated, 250 Hz) started", flush=True)
    if not args.no_gaze:
        if already_on_network("Gaze"):
            print("[mock] a Gaze stream is already on the network; not starting a simulated one", flush=True)
        else:
            gaze_out = make_gaze_outlet()
            print("[mock] GripSense-Gaze (simulated, 60 Hz) started", flush=True)
    if ecg_out is None and gaze_out is None:
        print("[mock] nothing to simulate; exiting", flush=True)
        return

    threading.Thread(target=marker_listener, daemon=True).start()
    ecg, gaze = EcgSim(rng), GazeSim(rng)
    t0 = pylsl.local_clock()
    n_ecg = n_gaze = 0
    last_report = time.monotonic()
    try:
        while True:
            now = pylsl.local_clock()
            if ecg_out is not None:
                target = int((now - t0) * ECG_HZ)
                if target > n_ecg:
                    times = [t0 + (n_ecg + i) / ECG_HZ for i in range(target - n_ecg)]
                    ecg_out.push_chunk([[ecg.sample(t)] for t in times], times[-1])
                    n_ecg = target
            if gaze_out is not None:
                target = int((now - t0) * GAZE_HZ)
                if target > n_gaze:
                    times = [t0 + (n_gaze + i) / GAZE_HZ for i in range(target - n_gaze)]
                    gaze_out.push_chunk([gaze.sample(t) for t in times], times[-1])
                    n_gaze = target
            if time.monotonic() - last_report > 30:
                last_report = time.monotonic()
                el = pylsl.local_clock() - t0
                print(f"[mock] {el:6.0f} s  ecg {n_ecg / el:6.1f} Hz  gaze {n_gaze / el:5.1f} Hz  "
                      f"episode {'open' if episode_open.is_set() else 'closed'}", flush=True)
            time.sleep(0.02)
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()


if __name__ == "__main__":
    main()
