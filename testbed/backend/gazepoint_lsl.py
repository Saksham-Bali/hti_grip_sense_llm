"""Gazepoint -> LSL bridge (lab-day device integration, spec 11 step 3).

    python gazepoint_lsl.py [--host 127.0.0.1] [--port 4242] [--width 1920] [--height 1080]

Gazepoint Control has no LSL output, but it serves the Open Gaze API on 127.0.0.1:4242. This script reads that
API and publishes one LSL stream, name "Gazepoint-Gaze", type "Gaze", which the testbed picks up like the mock
gaze stream (same channel labels first, so config/sensors.yaml needs no channel changes).

Channels:
  x_px, y_px        best point of gaze (BPOGX/BPOGY, 0..1 of the screen Control is set to) times --width/--height
  pupil_l_mm, pupil_r_mm   pupil diameter in mm (LPMM/RPMM), NaN when the eye is not valid
  valid             1 when the best point of gaze is valid (BPOGV), else 0
  pupil_l_px, pupil_r_px   pupil diameter in camera pixels (LPD/RPD), NaN when not valid (backup for mm)
  gp_time           Gazepoint's own TIME field (s), to line this stream up with Gazepoint Analysis exports

Timestamps: Gazepoint TIME mapped onto the LSL clock with the smallest observed delay, so samples keep the
tracker's own spacing. Gazepoint Control must be running (and calibrated) before this starts; the script waits
and reconnects if Control is closed. Ctrl+C stops it.
"""
from __future__ import annotations

import argparse
import math
import re
import socket
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
try:  # Windows consoles/log files are not UTF-8 by default
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

import pylsl  # noqa: E402

LABELS = ["x_px", "y_px", "pupil_l_mm", "pupil_r_mm", "valid", "pupil_l_px", "pupil_r_px", "gp_time"]
ENABLE = ["ENABLE_SEND_TIME", "ENABLE_SEND_POG_BEST", "ENABLE_SEND_PUPILMM",
          "ENABLE_SEND_PUPIL_LEFT", "ENABLE_SEND_PUPIL_RIGHT", "ENABLE_SEND_DATA"]
ATTR_RE = re.compile(r'(\w+)="([^"]*)"')
NAN = float("nan")


def _f(rec: dict, key: str) -> float:
    try:
        return float(rec[key])
    except (KeyError, ValueError):
        return NAN


def _valid(rec: dict, key: str) -> bool:
    v = _f(rec, key)
    return not math.isnan(v) and v >= 0.5


def parse_rec(line: str) -> dict | None:
    """Attributes of one <REC .../> line, or None for any other line (ACKs, NACKs)."""
    line = line.strip()
    if not line.startswith("<REC"):
        return None
    return dict(ATTR_RE.findall(line))


def to_sample(rec: dict, width: float, height: float) -> list[float]:
    ok = _valid(rec, "BPOGV")
    x = _f(rec, "BPOGX") * width if ok else NAN
    y = _f(rec, "BPOGY") * height if ok else NAN
    lmm = _f(rec, "LPMM") if _valid(rec, "LPMMV") else NAN
    rmm = _f(rec, "RPMM") if _valid(rec, "RPMMV") else NAN
    lpx = _f(rec, "LPD") if _valid(rec, "LPV") else NAN
    rpx = _f(rec, "RPD") if _valid(rec, "RPV") else NAN
    return [x, y, lmm, rmm, 1.0 if ok else 0.0, lpx, rpx, _f(rec, "TIME")]


def connect(host: str, port: int) -> socket.socket:
    while True:
        try:
            s = socket.create_connection((host, port), timeout=3.0)
            s.settimeout(5.0)
            for cmd in ENABLE:
                s.sendall(f'<SET ID="{cmd}" STATE="1" />\r\n'.encode())
            print(f"[gazepoint] connected to Gazepoint Control at {host}:{port}", flush=True)
            return s
        except OSError:
            print("[gazepoint] Gazepoint Control not reachable; is it open? retrying in 2 s", flush=True)
            time.sleep(2.0)


def lines(sock: socket.socket):
    buf = b""
    while True:
        chunk = sock.recv(65536)
        if not chunk:
            raise ConnectionError("Gazepoint Control closed the connection")
        buf += chunk
        while b"\n" in buf:
            line, buf = buf.split(b"\n", 1)
            yield line.decode("utf-8", errors="replace")


def measure_rate(sock: socket.socket, seconds: float = 2.0) -> tuple[float, list[dict]]:
    """Read records for a moment and return the tracker's rate (snapped to 60 or 150 Hz) and the records read."""
    recs: list[dict] = []
    end = time.monotonic() + seconds
    for line in lines(sock):
        rec = parse_rec(line)
        if rec is not None and "TIME" in rec:
            recs.append(rec)
        if time.monotonic() > end and len(recs) > 10:
            break
    t = [_f(r, "TIME") for r in recs]
    raw = (len(t) - 1) / (t[-1] - t[0]) if len(t) > 1 and t[-1] > t[0] else 60.0
    rate = min((60.0, 150.0), key=lambda r: abs(r - raw))
    print(f"[gazepoint] measured {raw:.1f} Hz -> nominal {rate:.0f} Hz", flush=True)
    return rate, recs


def make_outlet(rate: float) -> pylsl.StreamOutlet:
    info = pylsl.StreamInfo("Gazepoint-Gaze", "Gaze", len(LABELS), rate, pylsl.cf_double64, "gazepoint-gp3-bridge")
    d = info.desc()
    d.append_child_value("source", "device")
    d.append_child_value("manufacturer", "Gazepoint")
    chans = d.append_child("channels")
    for lab in LABELS:
        chans.append_child("channel").append_child_value("label", lab)
    return pylsl.StreamOutlet(info, chunk_size=0, max_buffered=360)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=4242)
    ap.add_argument("--width", type=float, default=None, help="participant screen width in px (default: sensors.yaml)")
    ap.add_argument("--height", type=float, default=1080.0, help="participant screen height in px")
    args = ap.parse_args()
    width = args.width
    if width is None:
        try:
            from config import sensors_config
            width = float((sensors_config().get("screen") or {}).get("width_px", 1920))
        except Exception:
            width = 1920.0

    outlet = None
    nominal = 60.0
    offset = None  # LSL clock minus Gazepoint TIME, smallest seen
    n = 0
    last_report = time.monotonic()
    while True:
        sock = connect(args.host, args.port)
        try:
            if outlet is None:
                rate, first = measure_rate(sock)
                outlet = make_outlet(rate)
                nominal = rate
                print(f"[gazepoint] LSL stream 'Gazepoint-Gaze' is up ({len(LABELS)} channels, width {width:.0f}px, "
                      f"height {args.height:.0f}px)", flush=True)
                pending = first
            else:
                pending = []
            offset = None  # Control may have restarted, so its TIME may have reset
            def push(rec: dict) -> None:
                nonlocal offset, n
                gt = _f(rec, "TIME")
                now = pylsl.local_clock()
                if math.isnan(gt):
                    outlet.push_sample(to_sample(rec, width, args.height), now)
                else:
                    d = now - gt
                    offset = d if offset is None or d < offset else offset
                    outlet.push_sample(to_sample(rec, width, args.height), gt + offset)
                n += 1
            for rec in pending:
                push(rec)
            win_n = win_valid = win_on = 0
            last_report = time.monotonic()
            for line in lines(sock):
                rec = parse_rec(line)
                if rec is None:
                    continue
                push(rec)
                win_n += 1
                ok = _valid(rec, "BPOGV")
                win_valid += ok
                win_on += ok and 0.0 <= _f(rec, "BPOGX") <= 1.0 and 0.0 <= _f(rec, "BPOGY") <= 1.0
                elapsed = time.monotonic() - last_report
                if elapsed > 10:
                    # FIX2-A2: report the tracker's real rate; on 20 Nov it fell to 23-35 Hz without anyone noticing
                    hz = win_n / elapsed
                    print(f"[gazepoint] {n} samples sent; {hz:.1f} Hz, valid {100.0 * win_valid / max(1, win_n):.0f}%, "
                          f"on-screen {100.0 * win_on / max(1, win_n):.0f}%", flush=True)
                    if hz < 50:
                        print(f"[gazepoint] WARNING: tracker at {hz:.0f} Hz (expected {nominal:.0f})."
                              " Stop Gazepoint Analysis recording / close other apps / plug in the charger.", flush=True)
                    last_report = time.monotonic()
                    win_n = win_valid = win_on = 0
        except KeyboardInterrupt:
            print("[gazepoint] stopped", flush=True)
            return 0
        except (OSError, ConnectionError) as e:
            print(f"[gazepoint] connection lost ({e}); reconnecting", flush=True)
            try:
                sock.close()
            except Exception:
                pass
            time.sleep(1.0)


if __name__ == "__main__":
    sys.exit(main())
