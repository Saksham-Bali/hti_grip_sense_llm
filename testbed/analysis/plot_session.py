"""Signals and markers of one session on a timeline.

    python analysis/plot_session.py data/sessions/DEV1_20261117_101500 [--out file.png]
Without --out the figure is saved as timeline.png inside the session folder.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from common import load_session, task_phases  # noqa: E402

SIGNALS = [("hr", "Heart rate (bpm)"), ("gaze", "Gaze switches / 20 s"), ("typing", "Typing score"), ("mouse", "Mouse px/s")]
EVENT_STYLE = {
    "failure_onset": ("tab:red", "-"),
    "trigger_point": ("tab:orange", "--"),
    "repair_sent": ("tab:purple", ":"),
    "resolution_sent": ("tab:green", "-"),
    "episode_closed": ("tab:green", ":"),
    "probe_open": ("tab:gray", ":"),
    "sync_key": ("black", "-."),
}


def fnum(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("session_dir")
    ap.add_argument("--out")
    args = ap.parse_args()
    d = Path(args.session_dir)
    sess = load_session(d)
    if sess is None:
        print("No session_meta.json in", d)
        return 1
    t0 = sess["meta"].get("started_lsl") or (sess["markers"][0]["lsl_timestamp"] if sess["markers"] else 0)
    rows = list(csv.DictReader(open(d / "features.csv", encoding="utf-8"))) if (d / "features.csv").exists() else []
    t = [float(r["lsl_timestamp"]) - t0 for r in rows]

    fig, axes = plt.subplots(len(SIGNALS) + 1, 1, figsize=(16, 11), sharex=True)
    for ax, (key, label) in zip(axes, SIGNALS):
        v = [fnum(r.get(f"{key}_value")) for r in rows]
        z = [fnum(r.get(f"{key}_z")) for r in rows]
        ax.plot(t, [x if x is not None else float("nan") for x in v], color="tab:blue", lw=1.2)
        ax.set_ylabel(label, fontsize=9)
        ax2 = ax.twinx()
        ax2.plot(t, [x if x is not None else float("nan") for x in z], color="tab:red", lw=0.8, alpha=0.6)
        ax2.axhline(1.5, color="tab:red", lw=0.5, ls="--", alpha=0.5)
        ax2.set_ylabel("z", color="tab:red", fontsize=8)
    # rule + episodes
    ax = axes[-1]
    ax.step(t, [int(r.get("rule") or 0) for r in rows], where="post", color="tab:red", label="sensor rule")
    ax.step(t, [int(r.get("in_episode") or 0) * 0.5 for r in rows], where="post", color="tab:orange", label="in episode (0.5)")
    ax.set_yticks([0, 0.5, 1])
    ax.set_ylabel("rule / episode", fontsize=9)
    ax.legend(loc="upper right", fontsize=8)
    ax.set_xlabel("seconds since session start")

    for p in task_phases(sess["markers"]):
        for a in axes:
            a.axvspan(p["start"] - t0, p["end"] - t0, color="tab:blue", alpha=0.04)
        axes[0].text(p["start"] - t0, 1.02, f"task {p['task_index']}: {p['task']}", transform=axes[0].get_xaxis_transform(), fontsize=8)
    for m in sess["markers"]:
        st = EVENT_STYLE.get(m["event"])
        if not st:
            continue
        x = m["lsl_timestamp"] - t0
        for a in axes:
            a.axvline(x, color=st[0], ls=st[1], lw=0.8, alpha=0.7)
        if m["event"] in ("failure_onset", "trigger_point"):
            lab = f"{m.get('episode')}" + (f" {m.get('source')}" if m["event"] == "trigger_point" else "")
            axes[-1].text(x, 0.9, lab, rotation=90, fontsize=7, va="top")
    fig.suptitle(f"{sess['meta'].get('participant_id')}  ({d.name})")
    fig.tight_layout()
    out = Path(args.out) if args.out else d / "timeline.png"
    fig.savefig(out, dpi=110)
    print("saved", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
