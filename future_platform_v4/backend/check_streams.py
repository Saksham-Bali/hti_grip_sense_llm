"""List every LSL stream on the network and check the ones in config/sensors.yaml (spec 6.8).

    python check_streams.py [--seconds 3]
"""
from __future__ import annotations

import argparse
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

import lsl_util  # noqa: E402
from config import stream_defs  # noqa: E402


def measure(info, seconds: float) -> tuple[int, float | None]:
    try:
        inlet = pylsl.StreamInlet(info, max_buflen=10)
        inlet.open_stream(timeout=3.0)
    except Exception:
        return 0, None
    n = 0
    first = last = None
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        _, ts = inlet.pull_chunk(timeout=0.2)
        if ts:
            n += len(ts)
            first = ts[0] if first is None else first
            last = ts[-1]
    inlet.close_stream()
    rate = (n - 1) / (last - first) if n > 1 and last and first and last > first else None
    return n, rate


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=3.0)
    args = ap.parse_args()
    print("Looking for LSL streams (2 s)...")
    infos = lsl_util.resolve_all(2.0)
    if not infos:
        print("No LSL streams found.")
    rows = []
    for info in infos:
        n, rate = measure(info, args.seconds)
        rows.append((info, n, rate))
        labels = lsl_util.channel_labels(info)
        src = lsl_util.stream_source(info)
        print(f"- {info.name():<26} type={info.type():<12} channels={info.channel_count():<3} "
              f"nominal={info.nominal_srate():>7.1f} Hz  measured={'%.1f Hz' % rate if rate else '-':>9}  "
              f"samples({args.seconds:.0f}s)={n:<5} source={src}  host={info.hostname()}")
        print(f"    channel labels: {labels}")

    print()
    ready = True
    for key, sdef in stream_defs().items():
        sdef = sdef or {}
        match = [r for r in rows if r[0].type() == sdef.get("type") and (not sdef.get("name") or r[0].name() == sdef.get("name"))]
        if not match:
            print(f"[MISSING] {key}: no stream of type '{sdef.get('type')}'" + (f" named '{sdef['name']}'" if sdef.get("name") else ""))
            ready = False
            continue
        info, n, rate = match[0]
        regular = info.nominal_srate() > 0
        if regular and n == 0:
            print(f"[SILENT]  {key}: {info.name()} is on the network but sent no samples")
            ready = False
        else:
            print(f"[OK]      {key}: {info.name()} ({'%.1f Hz' % rate if rate else 'irregular'})")
    print()
    print("READY" if ready else "NOT READY (the backend creates Markers/Interaction; start it with scripts\\start.ps1)")
    return 0 if ready else 1


if __name__ == "__main__":
    raise SystemExit(main())
