"""RQ2 robustness: does the repair effect hold in subsets and with other summaries?

Same method as analyze.py: per-person median per condition, paired Wilcoxon, median of the differences with a
bootstrap 95% CI, rank-biserial r. Subsets: the main sample (current protocol, P02-P16), with P01, without P10,
task 1 only, task 2 only, without the explanation loop (F2), repairs armed by the participant only, repairs armed
by the researcher key or the turn cap only; and per-person means instead of medians.
Writes final_out/rq2_robustness.csv.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze import boot_ci, mixed, paired  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "final_out"
OUTCOMES = (("time_to_code_s", True), ("frustration", True), ("trust", False), ("code_to_pass_s", True))


def paired_mean(E, col, lower_is_better=True):
    g = E.groupby(["participant", "repair"])[col].mean().unstack().dropna()
    if len(g) < 5 or True not in g.columns or False not in g.columns:
        return None
    d = (g[True] - g[False]).values
    return dict(outcome=col, n=int(len(g)), repair_median=float(g[True].mean()), no_repair_median=float(g[False].mean()),
                median_diff=float(np.mean(d)), ci95=boot_ci(d, np.mean), wilcoxon_p=float(stats.wilcoxon(g[True], g[False]).pvalue),
                n_better_with_repair=int((d < 0).sum() if lower_is_better else (d > 0).sum()))


def main() -> None:
    E = pd.read_pickle(OUT / "episodes_all.pkl")
    R = E[E.protocol == "current"]
    who = R.trig_source.fillna("none")
    subsets = {
        "main (P02-P16)": R,
        "with P01": E,
        "without P10": R[R.participant != "P10"],
        "task 1 only": R[R.task_index == 1],
        "task 2 only": R[R.task_index == 2],
        "without F2": R[R.episode != "F2"],
        "repairs armed by the participant": R[~R.repair.astype(bool) | who.isin(["explicit_text", "explicit_thumb"])],
        "repairs armed by researcher key or turn cap": R[~R.repair.astype(bool) | who.isin(["manual", "turn_cap"])],
    }
    rows = []
    for name, d in subsets.items():
        for col, lower in OUTCOMES:
            r = paired(d, col, lower)
            if r:
                rows.append(dict(subset=name, summary="per-person median", **r))
    for col, lower in OUTCOMES:
        r = paired_mean(R, col, lower)
        if r:
            rows.append(dict(subset="main (P02-P16)", summary="per-person mean", **r))
        m = mixed(R, col)
        if "coef" in m:
            rows.append(dict(subset="main (P02-P16)", summary="mixed model", outcome=col, n=m["n"], median_diff=m["coef"],
                             ci95=m["ci95"], wilcoxon_p=m["p"]))
    T = pd.DataFrame(rows)
    T["ci95"] = T.ci95.map(lambda c: [round(float(x), 2) for x in c] if isinstance(c, (list, tuple)) else c)
    T.to_csv(OUT / "rq2_robustness.csv", index=False)
    show = T[["subset", "summary", "outcome", "n", "median_diff", "ci95", "wilcoxon_p"]].copy()
    show["median_diff"] = show.median_diff.round(2)
    show["wilcoxon_p"] = show.wilcoxon_p.round(3)
    print(show.to_string(index=False))


if __name__ == "__main__":
    main()
