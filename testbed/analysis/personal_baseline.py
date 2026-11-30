"""Offline test of a per-person threshold trigger (FIX4, 26 Nov).

Question from the team: take each person's own baseline (from the rest period), set thresholds from it, and trigger when
the signals cross them during the tasks. Would that have caught the failures?

This replays one session's merged_windows.csv (2-s windows from merge_session.py) with two kinds of baseline:
  rest           the 60-s rest period only
  combined       rest + the calm task time before the first failure of each task, locked at that point
                 (the "comprehensive" baseline Fishel, Muth & Hoover 2007 recommend for real-time use)
For every signal it reports how different failure windows are from calm task windows (AUC; 0.5 = no difference,
direction shown), and how often a simple rule fires: |z| >= Z on >= K signals for >= N consecutive windows.

Run:  python analysis/personal_baseline.py data/sessions/<session>  [--exclude task:start_s ...]
      e.g. P01:  --exclude reservoir_sampling:820 --exclude bloom_filter:1633   (broken-file periods, REVIEW_FIXES_3)
Writes personal_baseline.json next to the input.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

SIGNALS = ["hr_bpm", "pupil_mm", "keys_per_s", "delete_per_s", "mouse_px_per_s", "code_chat_switches",
           "gaze_onscreen_frac"]
SD_FLOOR = {"hr_bpm": 2.0, "pupil_mm": 0.05, "keys_per_s": 0.2, "delete_per_s": 0.1, "mouse_px_per_s": 20.0,
            "code_chat_switches": 0.5, "gaze_onscreen_frac": 0.05}
SMOOTH_WINDOWS = 10           # 10 x 2 s = 20-s rolling mean, like the live rule
Z, K, N = 2.0, 2, 2           # rule: |z| >= 2 on >= 2 signals for >= 2 consecutive windows


def auc(pos: np.ndarray, neg: np.ndarray) -> float | None:
    pos, neg = pos[~np.isnan(pos)], neg[~np.isnan(neg)]
    if len(pos) < 5 or len(neg) < 5:
        return None
    ranks = pd.Series(np.concatenate([pos, neg])).rank().values
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("session")
    ap.add_argument("--exclude", action="append", default=[], help="task:start_s  drop that task's windows after start_s")
    a = ap.parse_args()
    sdir = Path(a.session)
    m = pd.read_csv(sdir / "merged_windows.csv")
    if "hr_ok" in m:
        m.loc[~m["hr_ok"].fillna(False).astype(bool), "hr_bpm"] = np.nan
    for c in SIGNALS:
        m[c] = m[c].rolling(SMOOTH_WINDOWS, min_periods=3).mean()
    m["state"] = np.where(m.phase == "rest", "rest",
                          np.where(m.phase == "task", np.where(m.episode.notna(), "failure", "calm"), "other"))
    for ex in a.exclude:
        task, t = ex.split(":")
        m.loc[(m.task == task) & (m.t_session_s > float(t)), "state"] = "excluded"
    # calm task time before the first failure of each task
    first_onset = m[m.state == "failure"].groupby("task").t_session_s.min()
    pre = m.apply(lambda r: r.state == "calm" and r.t_session_s < first_onset.get(r.task, np.inf), axis=1)
    baselines = {"rest": m.state == "rest", "combined": (m.state == "rest") | pre}

    out = {"session": sdir.name, "rule": f"|z|>={Z} on >={K} signals for >={N} windows", "baselines": {}}
    fail, calm = m.state == "failure", (m.state == "calm") & ~pre
    for name, bmask in baselines.items():
        res = {"baseline_windows": int(bmask.sum()), "signals": {}}
        zs = pd.DataFrame(index=m.index)
        for c in SIGNALS:
            b = m.loc[bmask, c].dropna()
            if len(b) < 10:
                res["signals"][c] = {"note": "too little baseline data"}
                continue
            sd = max(float(b.std()), SD_FLOOR[c])
            zs[c] = (m[c] - float(b.mean())) / sd
            ar = auc(m.loc[fail, c].values, m.loc[calm, c].values)
            res["signals"][c] = {"baseline_mean": round(float(b.mean()), 3), "baseline_sd": round(sd, 3),
                                 "median_z_failure": round(float(zs.loc[fail, c].median()), 2),
                                 "median_z_calm": round(float(zs.loc[calm, c].median()), 2),
                                 "auc_failure_vs_calm": None if ar is None else round(ar, 3)}
        hits = (zs.abs() >= Z).sum(axis=1) >= K
        fired = hits.rolling(N).sum() >= N
        res["rule_fires_pct"] = {"failure": round(100 * float(fired[fail].mean()), 1) if fail.any() else None,
                                 "calm": round(100 * float(fired[calm].mean()), 1) if calm.any() else None}
        eps = []
        for (task, ep), g in m[fail].groupby(["task", "episode"]):
            f = fired.loc[g.index]
            first = g.loc[f[f].index, "since_onset_s"].min() if f.any() else None
            eps.append({"task": task, "episode": ep, "fired": bool(f.any()),
                        "first_fire_s_after_onset": None if first is None or pd.isna(first) else round(float(first), 1)})
        res["episodes"] = eps
        out["baselines"][name] = res
    (sdir / "personal_baseline.json").write_text(json.dumps(out, indent=2))
    for name, res in out["baselines"].items():
        print(f"\n== baseline: {name} ({res['baseline_windows']} windows of 2 s)")
        print(f"{'signal':20s} {'z fail':>7s} {'z calm':>7s} {'AUC':>6s}")
        for c, r in res["signals"].items():
            if "note" in r:
                print(f"{c:20s} {r['note']}")
            else:
                print(f"{c:20s} {r['median_z_failure']:7.2f} {r['median_z_calm']:7.2f} {str(r['auc_failure_vs_calm']):>6s}")
        print("rule fires (% of windows):", res["rule_fires_pct"])
        print("episodes:", [(e["task"][:5], e["episode"], e["fired"], e["first_fire_s_after_onset"]) for e in res["episodes"]])


if __name__ == "__main__":
    main()
