"""One task of one participant, start to finish: failures, chat messages, typing and mouse, heart rate and pupil.

Usage: python fig_timeline.py P11 reservoir_sampling
Reads the session's GripSense-Markers.csv (wrong replies, repair or correct code, test passes), final_out/windows_all.csv
(2-s windows, per-person z-scores) and nlp_out/messages.csv (message times and complaint keywords; no text is plotted).
Writes final_out/fig_timeline_<participant>_<task>.png and the plotted values as a CSV beside it.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze as A  # noqa: E402  (deck style and fonts)
from build_tables import load_markers, sessions  # noqa: E402

OUT = A.OUT


def main(pid: str, task: str) -> None:
    mk = [m for m in load_markers(sessions()[pid]) if m.get("task") == task]
    t0 = next(m["_t"] for m in mk if m.get("event") == "phase_start" and m.get("kind") == "task")
    W = pd.read_csv(OUT / "windows_all.csv")
    W = W[(W.participant == pid) & (W.task == task) & (W.phase == "task")].copy()
    M = pd.read_csv(A.NLP, usecols=["participant", "task", "t", "keyword_hits", "context"])
    M = M[(M.participant == pid) & (M.task == task)]
    E = pd.read_pickle(OUT / "episodes_all.pkl")
    E = E[(E.participant == pid) & (E.task == task)]
    mins = lambda t: (np.asarray(t, float) - t0) / 60.0  # noqa: E731
    W["m"] = mins(W.lsl_t)

    fig, ax = plt.subplots(4, 1, figsize=(12.3, 4.9), sharex=True, gridspec_kw={"height_ratios": [1.35, 1, 1, 1]})
    for _, e in E.iterrows():
        end = e.res_t if np.isfinite(e.res_t) else e.close_t
        col = A.BLUE if e.repair else A.ORANGE
        for i, a in enumerate(ax):
            a.axvspan(mins(e.onset_t), mins(end), color=col, alpha=0.16 if i == 0 else 0.08, lw=0)
        rating = f" · {int(e.frustration)}/5" if np.isfinite(e.frustration) else ""
        ax[0].text((mins(e.onset_t) + mins(end)) / 2, 1.12, f"{e.episode}{rating}", ha="center", va="bottom",
                   fontsize=10.5, color=col, fontweight="semibold")
    # wrong replies, repair / correct code, test passes
    wr = [m["_t"] for m in mk if m.get("event") == "failure_render"]
    rs = [(m["_t"], str(m.get("kind", ""))) for m in mk if m.get("event") == "resolution_sent"]
    tp, best = [], 0            # moments when one more test passes than ever before in this task
    for m in mk:
        if m.get("event") == "test_result" and isinstance(m.get("results"), dict):
            n = sum(bool(v) for v in m["results"].values())
            if n > best:
                tp.append(m["_t"])
                best = n
    ax[0].vlines(mins(wr), 0.55, 0.95, color=A.INK, lw=1.2, label="wrong reply")
    for t, k in rs:
        rep = k.startswith("repair")
        ax[0].plot(mins(t), 0.75, marker="*" if rep else "D", ms=11 if rep else 6, color=A.BLUE if rep else A.ORANGE,
                   ls="none", label="repair (admit + correct code)" if rep else "correct code, no repair")
    kw = M.keyword_hits > 0
    ax[0].plot(mins(M.t[kw]), np.full(kw.sum(), 0.25), "o", ms=7, color=A.ORANGE, label="message with a complaint")
    ax[0].plot(mins(M.t[~kw]), np.full((~kw).sum(), 0.25), "o", ms=7, mfc="white", mec=A.GREY, label="other message")
    if tp:
        ax[0].plot(mins(tp), np.full(len(tp), 0.75), marker="$✓$", ms=10, color=A.INK, ls="none", label="one more test passes")
    ax[0].set_ylim(0, 1.45)
    ax[0].set_yticks([])
    h, lab = ax[0].get_legend_handles_labels()
    uniq = dict(zip(lab, h))
    ax[0].legend(uniq.values(), uniq.keys(), ncol=6, fontsize=9, frameon=False, loc="upper left", bbox_to_anchor=(0, -0.02))
    ax[0].spines["left"].set_visible(False)
    # activity
    ax[1].bar(W.m, W.keys_per_s, width=2 / 60, color=A.GREY, label="keys/s")
    ax[1].set_ylabel("keys/s", fontsize=10)
    a2 = ax[1].twinx()
    a2.plot(W.m, W.clicks, color=A.SLATE, lw=1, alpha=0.8)
    a2.set_ylabel("clicks", fontsize=10, color=A.SLATE)
    a2.spines["top"].set_visible(False)
    # physiology (20-s rolling mean of per-person z)
    ax[2].plot(W.m, W.hr_z_r20, color=A.BLUE, lw=1.6)
    ax[2].axhline(0, color=A.GREY, lw=0.6)
    ax[2].set_ylabel("heart rate\n(z)", fontsize=10)
    ax[3].plot(W.m, W.pupil_mm_z_r20, color=A.SLATE, lw=1.6)
    ax[3].axhline(0, color=A.GREY, lw=0.6)
    ax[3].set_ylabel("pupil\n(z)", fontsize=10)
    ax[3].set_xlabel("minutes from task start")
    for a in ax[1:]:
        a.tick_params(labelsize=9)
    fig.align_ylabels(ax)
    fig.tight_layout(h_pad=0.4)
    stem = f"fig_timeline_{pid}_{task}"
    fig.savefig(OUT / f"{stem}.png", dpi=200)
    W[["m", "episode", "keys_per_s", "clicks", "hr_z_r20", "pupil_mm_z_r20"]].to_csv(OUT / f"{stem}_data.csv", index=False)
    print(OUT / f"{stem}.png")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
