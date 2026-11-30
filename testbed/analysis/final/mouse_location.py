"""Does WHERE the mouse is matter, not just clicks and speed? A hardware-free stand-in for gaze location.

For each 2-s window: share of time the mouse pointer was over the chat panel (x beyond the editor's share of the window
width, from the page's own layout event) and the number of editor<->chat crossings, with the last known position held
between moves. Same treatment as the other signals: per-person robust z against calm windows, 20-s rolling mean and
slope, leave-one-participant-out logistic regression (as the single-signal groups in analyze.py).
Also compares it with the eye tracker's gaze-location group.

Inputs: data/sessions/*/GripSense-Interaction.csv, final_out/windows_all.csv. Writes final_out/mouse_location.json.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze import lopo  # noqa: E402
from build_tables import sessions  # noqa: E402
from checks import activity_columns, auc_per_person  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "final_out"
STEP = 0.25   # resampling step for the pointer position (s)


def mouse_track(path: Path) -> tuple[np.ndarray, np.ndarray]:
    t, x, layout = [], [], (1920.0, 0.55)
    with open(path, encoding="utf-8") as f:
        r = csv.reader(f)
        next(r, None)
        for row in r:
            try:
                j = json.loads(row[1])
            except (json.JSONDecodeError, IndexError):
                continue
            ev = j.get("event")
            if ev == "layout":
                layout = (float(j.get("width") or 1920), float(j.get("editorFraction") or 0.55))
            elif ev in ("mouse_move", "click") and j.get("x") is not None:
                t.append(float(row[0]))
                x.append(1.0 if float(j["x"]) > layout[0] * layout[1] else 0.0)
    return np.array(t), np.array(x)


def window_features(W: pd.DataFrame, t: np.ndarray, x: np.ndarray) -> pd.DataFrame:
    grid = np.arange(W.lsl_t.min() - 2, W.lsl_t.max() + 2, STEP)
    idx = np.searchsorted(t, grid, side="right") - 1
    pos = np.where(idx >= 0, x[np.clip(idx, 0, None)], np.nan)
    rows = []
    for lt in W.lsl_t.values:
        m = (grid >= lt) & (grid < lt + 2)
        p = pos[m]
        p = p[~np.isnan(p)]
        rows.append((p.mean() if len(p) else np.nan, float(np.abs(np.diff(p)).sum()) if len(p) > 1 else 0.0))
    return pd.DataFrame(rows, columns=["mouse_chat_frac", "mouse_switches"], index=W.index)


def main() -> None:
    W = pd.read_csv(OUT / "windows_all.csv")
    parts = []
    for pid, d in sessions().items():
        w = W[W.participant == pid].copy()
        t, x = mouse_track(d / "GripSense-Interaction.csv")
        if len(t) < 10 or w.empty:
            continue
        parts.append(pd.concat([w, window_features(w, t, x)], axis=1))
    W = pd.concat(parts)
    cols = ["mouse_chat_frac", "mouse_switches"]
    for c in cols:   # per-person robust z against rest + calm windows, then 20-s rolling mean and slope
        z = []
        for _, g in W.groupby("participant"):
            b = g.loc[(g.phase == "rest") | (g.calm == 1), c].dropna()
            med = b.median() if len(b) >= 10 else g[c].median()
            mad = (b - med).abs().median() * 1.4826 if len(b) >= 10 else g[c].std()
            mad = mad if np.isfinite(mad) and mad > 1e-9 else (g[c].std() or 1.0)
            zz = ((g[c] - med) / mad).clip(-10, 10)
            z.append(pd.DataFrame({c + "_z": zz, c + "_z_r20": zz.rolling(10, min_periods=3).mean(),
                                   c + "_z_slope": zz.diff(5) / 10.0}, index=g.index))
        W = W.join(pd.concat(z))
    W = activity_columns(W)
    D = W[W.label.notna() & W.phase.eq("task")].copy()
    D["label"] = D.label.astype(int)
    D = D[D.participant.map(D.groupby("participant").label.nunique()) == 2].reset_index(drop=True)
    feats = [c + s for c in cols for s in ("_z", "_z_r20", "_z_slope")]
    gaze = [c + s for c in ("gaze_valid_frac_z", "gaze_onscreen_frac_z", "code_chat_switches_z") for s in ("", "_r20", "_slope")]
    res = {}
    for name, f in [("mouse location", feats), ("gaze location (eye tracker)", gaze), ("mouse + gaze location", feats + gaze)]:
        pred, r = lopo(D, f, "LR")
        D["pred_" + name.split()[0] + str(len(f))] = pred
        res[name] = dict(auroc_mean=round(r["auroc_mean"], 3), auroc_ci95=[round(v, 3) for v in r["auroc_ci95"]])
        print(name, res[name], flush=True)
    res["windows"] = int(len(D))
    # is it just chat use? same predictions, scored only inside chat-active / chat-idle windows (as in checks.py)
    active = (D.chat_keys > 0) | (D.chat_sent > 0) | (D.chat_gaze >= 0.5)
    mcol = "pred_mouse" + str(len(feats))
    res["mouse_location_chat_active_only"] = auc_per_person(D[active], mcol)
    res["mouse_location_chat_idle_only"] = auc_per_person(D[~active], mcol)
    ok = D[["mouse_chat_frac", "chat_gaze"]].dropna()
    res["mouse_vs_gaze_on_chat_r"] = round(float(ok.corr().iloc[0, 1]), 3)
    print({k: res[k] for k in ("mouse_location_chat_active_only", "mouse_location_chat_idle_only", "mouse_vs_gaze_on_chat_r")})
    res["mouse_in_chat_failure_vs_calm"] = dict(failure=round(float(D[D.label == 1].mouse_chat_frac.mean()), 3),
                                                calm=round(float(D[D.label == 0].mouse_chat_frac.mean()), 3))
    print(res["mouse_in_chat_failure_vs_calm"])
    from analyze import GROUPS, expand
    base = [c for cols_ in GROUPS.values() for c in expand(cols_)]
    for name, f in [("all signals (RF)", base), ("all signals + mouse location (RF)", base + feats)]:
        r = lopo(D, f, "RF")[1]
        res[name] = dict(auroc_mean=round(r["auroc_mean"], 3), auroc_ci95=[round(v, 3) for v in r["auroc_ci95"]])
        print(name, res[name], flush=True)
    (OUT / "mouse_location.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
