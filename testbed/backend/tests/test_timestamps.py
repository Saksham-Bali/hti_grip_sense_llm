"""FIX2-A1: recorded timestamps must equal the pushed ones even when a 60 Hz device slows down."""
from __future__ import annotations

import csv
import threading
import time

import pylsl

from recorder import StreamRecorder


def test_recorder_keeps_irregular_timestamps(tmp_path):
    info = pylsl.StreamInfo("Test-Gaze-FIX2", "TestGazeFIX2", 2, 60.0, pylsl.cf_double64, "fix2-test")
    outlet = pylsl.StreamOutlet(info)
    stop = threading.Event()
    rec = StreamRecorder("testgaze", {"name": "Test-Gaze-FIX2", "type": "TestGazeFIX2"}, tmp_path, stop)
    rec.start()
    t_end = time.monotonic() + 8
    while rec.file is None and time.monotonic() < t_end:
        time.sleep(0.05)
    assert rec.file is not None, "recorder did not connect"
    time.sleep(0.5)
    t0 = pylsl.local_clock()
    pushed = []
    for i in range(120):
        if i >= 60 and i % 2:          # the device halves its rate in the second half
            continue
        ts = t0 + i / 60.0
        outlet.push_sample([float(i), 0.0], ts)
        pushed.append(ts)
        time.sleep(1 / 120)
    time.sleep(2.0)
    stop.set()
    rec.join(timeout=5)
    rows = list(csv.reader(open(tmp_path / "Test-Gaze-FIX2.csv", encoding="utf-8")))[1:]
    got = [float(r[0]) for r in rows]
    assert len(got) == len(pushed)
    assert max(abs(a - b) for a, b in zip(got, pushed)) < 0.005
