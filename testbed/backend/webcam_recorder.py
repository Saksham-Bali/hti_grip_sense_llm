"""Webcam recording on the LSL clock (spec 6.9). Run by hand, only when the participant ticked the webcam box.

    python backend/webcam_recorder.py --participant P07 [--camera 0]

Writes data/webcam/<participant>_<YYYYmmdd_HHMMSS>/webcam.mp4 and frames.csv (frame, lsl_timestamp, unix_time).
Stop with Ctrl+C.
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import cv2  # noqa: E402
import pylsl  # noqa: E402

from config import WEBCAM_DIR  # noqa: E402

W, H, FPS = 640, 480, 30


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--participant", required=True)
    ap.add_argument("--camera", type=int, default=0)
    args = ap.parse_args()

    out_dir = WEBCAM_DIR / f"{args.participant}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    out_dir.mkdir(parents=True, exist_ok=True)
    backend = cv2.CAP_DSHOW if sys.platform.startswith("win") else cv2.CAP_ANY
    cap = cv2.VideoCapture(args.camera, backend)
    if not cap.isOpened():
        cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print(f"Could not open camera {args.camera}")
        return 1
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, H)
    cap.set(cv2.CAP_PROP_FPS, FPS)
    writer = cv2.VideoWriter(str(out_dir / "webcam.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    f = open(out_dir / "frames.csv", "w", newline="", encoding="utf-8")
    w = csv.writer(f)
    w.writerow(["frame", "lsl_timestamp", "unix_time"])
    print(f"Recording camera {args.camera} to {out_dir}  (Ctrl+C to stop)", flush=True)
    n = 0
    last_report = time.monotonic()
    n_at_report = 0
    try:
        while True:
            ok, frame = cap.read()
            ts, ut = pylsl.local_clock(), time.time()
            if not ok:
                time.sleep(0.01)
                continue
            if frame.shape[1] != W or frame.shape[0] != H:
                frame = cv2.resize(frame, (W, H))
            writer.write(frame)
            w.writerow([n, f"{ts:.6f}", f"{ut:.6f}"])
            n += 1
            if time.monotonic() - last_report >= 10:
                fps = (n - n_at_report) / (time.monotonic() - last_report)
                print(f"{n} frames, {fps:.1f} fps", flush=True)
                f.flush()
                last_report, n_at_report = time.monotonic(), n
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        writer.release()
        f.flush()
        f.close()
        print(f"Stopped after {n} frames. Saved in {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
