"""Detection (RQ1) robustness and extra-feature checks.

1. Adds the extra keystroke, mouse and gaze features from extra_features.py to the all-signals model, with the
   task-progress features (which overlap with how failures are defined) kept separate.
2. Robustness of the all-signals model: without P01 (older protocol); only participants with usable heart rate and
   valid gaze in at least 30% of task windows; failure label starting at the 1st wrong reply instead of the 2nd.

Inputs: final_out/windows_all.csv (from analyze.py) and final_out/extra/features_extra.csv, made with
python extra_features.py --data ../../data/sessions --out ../final_out/extra (kept out of final_out itself so that
analyze.py does not pick it up). Writes final_out/extra_checks.json.
Random forest, leave-one-participant-out, as in analyze.py.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze import GROUPS, expand, lopo  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "final_out"
NONCIRC = ["k_hold_ms_med", "k_flight_ms_med", "k_del_bursts", "k_del_frac", "k_chat_frac", "rage_clicks",
           "m_speed_med", "m_jerk_med", "idle_s", "sacc_amp_med_px", "fix_dur_med_ms", "blink_per_min"]
TASK = ["since_test_gain_s", "apply_20s", "runs_20s", "tests_passed"]


def summ(r):
    return {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items() if k != "per_participant"} | {
        "participants": len(r["per_participant"]),
        "per_person_median": round(float(np.nanmedian(list(r["per_participant"].values()))), 3)}


def main() -> None:
    W = pd.read_csv(OUT / "windows_all.csv")
    W["lsl_t"] = W.lsl_t.round(3)
    base = [c for cols in GROUPS.values() for c in expand(cols)]

    # extra features, per-person robust z against calm windows (as the hook in analyze.py)
    X = pd.read_csv(OUT / "extra" / "features_extra.csv")
    X["lsl_t"] = X.lsl_t.round(3)
    W = W.merge(X[["participant", "lsl_t"] + NONCIRC + TASK], on=["participant", "lsl_t"], how="left")
    for c in NONCIRC + TASK:
        b = W[W.label == 0].groupby("participant")[c].agg(med="median", mad=lambda s: (s - s.median()).abs().median() * 1.4826)
        W = W.join(b, on="participant")
        W[c + "_z"] = ((W[c] - W.med) / W.mad.replace(0, np.nan)).clip(-10, 10)
        W = W.drop(columns=["med", "mad"])
    nc = [c + "_z" for c in NONCIRC]
    tk = [c + "_z" for c in TASK]

    def data(W, label="label"):
        D = W[W[label].notna() & W.phase.eq("task")].copy()
        D["label"] = D[label].astype(int)
        return D[D.participant.map(D.groupby("participant").label.nunique()) == 2].reset_index(drop=True)

    D = data(W)
    res = {}
    for name, feats, d in [("all signals (main result)", base, D),
                           ("all signals + extra keystroke, mouse, gaze", base + nc, D),
                           ("extra keystroke, mouse, gaze only", nc, D),
                           ("all signals + extra + task progress (overlaps label)", base + nc + tk, D)]:
        res[name] = summ(lopo(d, feats, "RF")[1])
        print(name, res[name]["auroc_mean"], flush=True)

    res["without P01"] = summ(lopo(D[D.participant != "P01"].reset_index(drop=True), base, "RF")[1])
    q = W[W.phase.eq("task")].groupby("participant").agg(hr=("hr_ok", "mean"), gaze=("gaze_valid_frac", "mean"))
    keep = q[(q.hr >= 0.3) & (q.gaze >= 0.3)].index
    res["usable heart rate and gaze >= 30%"] = summ(lopo(D[D.participant.isin(keep)].reset_index(drop=True), base, "RF")[1])
    res["usable heart rate and gaze >= 30%"]["kept"] = sorted(keep)

    W["label1"] = np.where((W.label == 1) | (W.episode.notna() & (W.episode_turn == 1)), 1,
                           np.where(W.label == 0, 0, np.nan))
    res["label from the 1st wrong reply"] = summ(lopo(data(W, "label1"), base, "RF")[1])
    for k in ("without P01", "usable heart rate and gaze >= 30%", "label from the 1st wrong reply"):
        print(k, res[k]["auroc_mean"], flush=True)
    (OUT / "extra_checks.json").write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
