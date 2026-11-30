"""Offline closed-loop check: if the live trigger had been "complaint text OR the trained sensor model", when would
repair have been armed, compared with the triggers used in the study (researcher key, complaint words, turn cap,
thumbs-down, fixed sensor rule)?

Policy simulated, per failure: a flag is the first complaining or negative message, or the first time the person's
smoothed model score passes their own calm-window threshold (both from checks.py, leave-one-participant-out). As in the
study, repair can only be armed from the 2nd wrong reply, so trigger time = max(first flag, 2nd wrong reply). A flag
raised before the 2nd wrong reply is assumed to still hold at that moment (an approximation).

Input: final_out/text_vs_sensor_failures.csv. Writes final_out/closed_loop_sim.json.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[1] / "final_out"


def policy(T: pd.DataFrame, cols: list[str]) -> pd.Series:
    first = T[cols].min(axis=1, skipna=True)
    return np.maximum(first, T.t2_s).where(first.notna())


def main() -> None:
    T = pd.read_csv(OUT / "text_vs_sensor_failures.csv")
    T = T[T.t2_s.notna()].copy()                       # failures that reached a 2nd wrong reply
    res = {"failures_with_2nd_wrong_reply": int(len(T))}
    for name, key, cols in [("text or sensors", "any", ["text_t", "sensor_t"]), ("text only", "text", ["text_t"]),
                            ("sensors only", "sensor", ["sensor_t"])]:
        a = policy(T, cols)
        d = a - T.t2_s
        res[name] = dict(armed_pct=round(float(100 * a.notna().mean()), 1),
                         armed_at_2nd_wrong_reply_pct=round(float(100 * (d == 0).mean()), 1),
                         median_s_after_2nd_wrong_reply=round(float(d.median()), 1))
        T["auto_" + key] = a
    # versus the study's own trigger, in repair failures where it fired
    R = T[(T.repair == True) & T.trig_s.notna() & T.auto_any.notna()].copy()  # noqa: E712
    R["gain"] = R.trig_s - R.auto_any
    res["vs_study_trigger"] = dict(
        repair_failures=int(len(R)),
        auto_earlier_or_same_pct=round(float(100 * (R.gain >= 0).mean()), 1),
        median_s_earlier=round(float(R.gain.median()), 1),
        by_study_trigger={k: dict(n=int(len(g)), median_s_earlier=round(float(g.gain.median()), 1))
                          for k, g in R.groupby(R.trig_source.fillna("none"))})
    (OUT / "closed_loop_sim.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
