"""Detection (RQ1) broken down: failure windows of each type (F1-F4) and each wrong-reply count vs calm windows.

Uses the leave-one-participant-out predictions of the best all-signals model (final_out/detection_predictions.csv)
and the window table (final_out/windows_all.csv). AUROC per participant, then the mean, as in analyze.py.
Writes final_out/detection_by_type.json.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

OUT = Path(__file__).resolve().parents[1] / "final_out"


def mean_auc(d: pd.DataFrame, pos: pd.Series) -> dict:
    vals = []
    for _, g in d[pos | (d.label == 0)].groupby("participant"):
        y = (g.label == 1).astype(int)
        if y.nunique() == 2:
            vals.append(roc_auc_score(y, g.pred_best))
    return dict(auroc_mean=round(float(np.mean(vals)), 3) if vals else None, participants=len(vals),
                failure_windows=int(pos.sum()))


def main() -> None:
    P = pd.read_csv(OUT / "detection_predictions.csv")
    W = pd.read_csv(OUT / "windows_all.csv", usecols=["participant", "lsl_t", "episode_turn", "repair"])
    P["lsl_t"], W["lsl_t"] = P.lsl_t.round(3), W.lsl_t.round(3)
    D = P.merge(W, on=["participant", "lsl_t"], how="left")
    res = {"by_failure_type": {}, "by_wrong_reply": {}, "by_condition": {}}
    for ep in ["F1", "F2", "F3", "F4"]:
        res["by_failure_type"][ep] = mean_auc(D, (D.label == 1) & (D.episode == ep))
    res["by_wrong_reply"]["2nd"] = mean_auc(D, (D.label == 1) & (D.episode_turn == 2))
    res["by_wrong_reply"]["3rd or later"] = mean_auc(D, (D.label == 1) & (D.episode_turn >= 3))
    for name, flag in [("repair", True), ("no repair", False)]:
        res["by_condition"][name] = mean_auc(D, (D.label == 1) & (D.repair == flag))
    (OUT / "detection_by_type.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res))


if __name__ == "__main__":
    main()
