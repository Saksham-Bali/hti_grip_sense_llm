"""Was the repair actually delivered, and does the time result hold when every failure is counted?

In the study a repair was delivered with the participant's next message after a trigger, so in some repaired failures
the correct code never came before the task timer ended. Without repair the correct code always came after the 3rd
wrong reply. This script
1. counts delivered vs undelivered correct code per condition (code failures F1/F3/F4), with what armed it;
2. compares time from onset to correct code counting every failure (intention to treat): Kaplan-Meier with failures
   that never got the correct code censored at their close, a log-rank test, and per-person medians where an
   undelivered failure counts as its time to close (a lower bound);
3. checks the frustration ratings of undelivered failures (none were rated) and how the frustration result changes
   if they are counted: at the person's own no-repair median, and in the worst case (rated 5).
Writes final_out/repair_delivery.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze import mixed, paired  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "final_out"


def km_median(t, e):
    order = np.argsort(t)
    t, e = t[order], e[order]
    s, n = 1.0, len(t)
    for i in range(len(t)):
        if e[i]:
            s *= 1 - 1 / (n - i)
            if s <= 0.5:
                return float(t[i])
    return float("nan")


def logrank(t1, e1, t2, e2):
    times = np.unique(np.r_[t1[e1], t2[e2]])
    o_m_e, var = 0.0, 0.0
    for u in times:
        n1, n2 = (t1 >= u).sum(), (t2 >= u).sum()
        d1, d2 = ((t1 == u) & e1).sum(), ((t2 == u) & e2).sum()
        n, d = n1 + n2, d1 + d2
        if n < 2:
            continue
        o_m_e += d1 - d * n1 / n
        var += d * (n1 / n) * (n2 / n) * (n - d) / (n - 1)
    chi = o_m_e ** 2 / var if var > 0 else 0.0
    return float(1 - stats.chi2.cdf(chi, 1))


def main() -> None:
    E = pd.read_pickle(OUT / "episodes_all.pkl")
    C = E[E.episode.isin(["F1", "F3", "F4"]) & (E.protocol == "current")].copy()
    C["delivered"] = C.res_t.notna()
    C["t_end"] = np.where(C.delivered, C.res_t - C.onset_t, C.close_t - C.onset_t)
    res = {"code_failures": {}}
    for rep, g in C.groupby("repair"):
        k = "repair" if rep else "no repair"
        res["code_failures"][k] = dict(n=int(len(g)), correct_code_shown=int(g.delivered.sum()),
                                       passed_test=int(g.pass_t.notna().sum()),
                                       passed_given_shown_pct=round(100 * g[g.delivered].pass_t.notna().mean(), 1),
                                       undelivered_close_reasons=g[~g.delivered].close_reason.value_counts().to_dict(),
                                       undelivered_trigger=g[~g.delivered].trig_source.fillna("none").value_counts().to_dict(),
                                       undelivered_rated=int(g[~g.delivered].frustration.notna().sum()))
    r, n = C[C.repair.astype(bool)], C[~C.repair.astype(bool)]
    ok = lambda g: g.t_end.notna().values  # noqa: E731
    res["km_time_to_correct_code_s"] = dict(
        repair_median=km_median(r.t_end.values[ok(r)], r.delivered.values[ok(r)]),
        no_repair_median=km_median(n.t_end.values[ok(n)], n.delivered.values[ok(n)]),
        logrank_p=logrank(r.t_end.values[ok(r)], r.delivered.values[ok(r)], n.t_end.values[ok(n)], n.delivered.values[ok(n)]))
    C["time_itt_lower_bound_s"] = C.t_end
    res["per_person_itt_lower_bound"] = paired(C, "time_itt_lower_bound_s", True)
    res["per_person_delivered_only"] = paired(C, "time_to_code_s", True)
    R = E[E.protocol == "current"].copy()
    und = R.repair.astype(bool) & R.episode.isin(["F1", "F3", "F4"]) & R.res_t.isna()
    sens = {}
    for name, val in [("undelivered rated 5 (worst case)", 5.0),
                      ("undelivered rated at the person's own no-repair median", "own")]:
        X = R.copy()
        if val == "own":
            med = X[~X.repair.astype(bool)].groupby("participant").frustration.median()
            X.loc[und, "frustration"] = X.loc[und, "participant"].map(med)
        else:
            X.loc[und, "frustration"] = val
        p, m = paired(X, "frustration", True), mixed(X, "frustration")
        sens[name] = dict(n=p["n"], median_diff=p["median_diff"], ci95=p["ci95"], wilcoxon_p=round(p["wilcoxon_p"], 3),
                          mixed_coef=round(m["coef"], 2), mixed_p=round(m["p"], 3))
    res["frustration_sensitivity_undelivered"] = sens
    (OUT / "repair_delivery.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
