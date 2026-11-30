"""B2 statistics + figure: failure vs calm windows for each extra feature.

Usage: python b2_report.py --data data --out out     (needs out/features_extra.csv from extra_features.py)
Writes out/B2_stats.csv, out/window_labels_B.csv, out/B2_features.png and prints a markdown table.

Labels (brief section 2):
  failure: episode not empty and episode_turn >= 2
  calm:    phase == task, episode empty, window start >= 30 s after the end of the last window of the previous episode
           (same session), and window start >= 10 s after the task phase started (first task window)
Per participant and feature: z = (x - calm median) / (1.4826 * calm MAD); if the calm MAD is 0 the calm SD is used;
if that is 0 too the feature is skipped for that participant. Window z-scores are clipped to +-10. Then mean z in failure minus mean z in calm, Wilcoxon
signed-rank across participants (two-sided), matched-pairs rank-biserial r, 95% t-CI of the mean difference, and the
per-participant AUROC of the raw feature (failure = positive; > 0.5 means higher in failure). Participants need >= 5
failure and >= 5 calm windows with a value. Holm correction over the features.
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

from extra_features import FEATURES

INK, SLATE, BLUE, LBLUE, ORANGE, GREY = "#1B2430", "#465061", "#2A5A8C", "#9DB4CF", "#A34F1C", "#8A93A3"
ZCLIP = 10.0  # window z-scores clipped to +-10 so heavy-tailed features (mouse jerk) do not dominate a mean
TASK_FEATS = {"runs_20s", "apply_20s", "tests_passed", "since_test_gain_s"}
GROUP = {"k_hold_ms_med": "Keystroke", "k_flight_ms_med": "Keystroke", "k_del_frac": "Keystroke",
         "k_del_bursts": "Keystroke", "k_chat_frac": "Keystroke", "rage_clicks": "Mouse", "m_speed_med": "Mouse",
         "m_jerk_med": "Mouse", "idle_s": "Mouse", "runs_20s": "Task", "apply_20s": "Task", "tests_passed": "Task",
         "since_test_gain_s": "Task", "blink_per_min": "Gaze", "fix_dur_med_ms": "Gaze", "sacc_amp_med_px": "Gaze"}


def label_windows(W):
    W = W.copy()
    ep = W["episode"].notna() & (W["episode"].astype(str) != "")
    turn = pd.to_numeric(W["episode_turn"], errors="coerce")
    lab = np.full(len(W), "", dtype=object)
    lab[(ep & (turn >= 2)).values] = "failure"
    # time since the last episode window ended, and since the task phase started
    last_ep_end = np.nan
    phase_start = np.nan
    prev_phase = None
    t = W["lsl_t"].values
    for i in range(len(W)):
        ph = W["phase"].iat[i]
        if ph != prev_phase:
            phase_start = t[i]
            prev_phase = ph
        if ep.iat[i]:
            last_ep_end = t[i] + 2.0
            continue
        if ph == "task":
            ok_ep = np.isnan(last_ep_end) or t[i] >= last_ep_end + 30.0
            ok_ph = t[i] >= phase_start + 10.0
            if ok_ep and ok_ph:
                lab[i] = "calm"
    W["label"] = lab
    return W


def load_labels(data):
    parts = []
    for s in sorted(os.listdir(data)):
        p = os.path.join(data, s, "merged_windows.csv")
        if not os.path.exists(p):
            continue
        W = pd.read_csv(p)
        W = label_windows(W)
        W["participant"] = s.split("_")[0]
        W["lsl_t"] = W["lsl_t"].round(3)
        parts.append(W[["participant", "lsl_t", "phase", "task", "episode", "episode_turn", "repair", "label"]])
    return pd.concat(parts, ignore_index=True)


def set_font():
    names = {f.name for f in font_manager.fontManager.ttflist}
    fam = "IBM Plex Sans" if "IBM Plex Sans" in names else "DejaVu Sans"
    plt.rcParams.update({"font.family": fam, "font.size": 9, "axes.edgecolor": SLATE, "axes.labelcolor": INK,
                         "xtick.color": SLATE, "ytick.color": SLATE, "text.color": INK})
    return fam


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="out")
    a = ap.parse_args()
    F = pd.read_csv(os.path.join(a.out, "features_extra.csv"))
    F["lsl_t"] = F["lsl_t"].round(3)
    L = load_labels(a.data)
    L.to_csv(os.path.join(a.out, "window_labels_B.csv"), index=False)
    D = F.merge(L[["participant", "lsl_t", "label"]], on=["participant", "lsl_t"], how="left")
    assert len(D) == len(F)
    D = D[D["label"].isin(["failure", "calm"])]
    print("labelled windows:", D["label"].value_counts().to_dict())

    rows, per_p = [], {}
    for f in FEATURES:
        diffs, aucs, pids = [], [], []
        for p, g in D.groupby("participant"):
            x = g[[f, "label"]].dropna()
            c, fl = x[x.label == "calm"][f].values, x[x.label == "failure"][f].values
            if len(c) < 5 or len(fl) < 5:
                continue
            m = np.median(c)
            s = 1.4826 * np.median(np.abs(c - m))
            if s == 0:
                s = np.std(c, ddof=1)
            if not np.isfinite(s) or s == 0:
                continue
            diffs.append(np.clip((fl - m) / s, -ZCLIP, ZCLIP).mean() - np.clip((c - m) / s, -ZCLIP, ZCLIP).mean())
            y = np.r_[np.ones(len(fl)), np.zeros(len(c))]
            aucs.append(roc_auc_score(y, np.r_[fl, c]))
            pids.append(p)
        diffs, aucs = np.array(diffs), np.array(aucs)
        n = len(diffs)
        per_p[f] = pd.DataFrame({"participant": pids, "z_diff": diffs, "auroc": aucs})
        if n >= 3:
            w = stats.wilcoxon(diffs) if np.any(diffs != 0) else None
            pval = w.pvalue if w is not None else 1.0
            nz = diffs[diffs != 0]
            rk = stats.rankdata(np.abs(nz))
            rrb = (rk[nz > 0].sum() - rk[nz < 0].sum()) / rk.sum() if len(nz) else 0.0
            se = diffs.std(ddof=1) / np.sqrt(n)
            h = stats.t.ppf(0.975, n - 1) * se
        else:
            pval, rrb, h = np.nan, np.nan, np.nan
        rows.append(dict(feature=f, group=GROUP[f], n_participants=n, mean_z_diff=diffs.mean() if n else np.nan,
                         ci_low=diffs.mean() - h if n else np.nan, ci_high=diffs.mean() + h if n else np.nan,
                         median_z_diff=np.median(diffs) if n else np.nan,
                         n_higher_in_failure=int((diffs > 0).sum()), wilcoxon_p=pval, rank_biserial_r=rrb,
                         mean_auroc=aucs.mean() if n else np.nan, sd_auroc=aucs.std(ddof=1) if n > 1 else np.nan,
                         overlaps_failure_definition=f in TASK_FEATS))
    S = pd.DataFrame(rows)
    # Holm
    p = S["wilcoxon_p"].fillna(1).values
    o = np.argsort(p)
    adj = np.empty_like(p)
    run = 0
    for k, i in enumerate(o):
        run = max(run, min(1, (len(p) - k) * p[i]))
        adj[i] = run
    S["holm_p"] = adj
    S["abs_auc_dev"] = (S["mean_auroc"] - 0.5).abs()
    S = S.sort_values("abs_auc_dev", ascending=False).drop(columns="abs_auc_dev")
    S.to_csv(os.path.join(a.out, "B2_stats.csv"), index=False)
    pd.concat({k: v for k, v in per_p.items()}, names=["feature"]).reset_index(level=0).to_csv(
        os.path.join(a.out, "B2_per_participant.csv"), index=False)

    # figure
    fam = set_font()
    P = S.sort_values("mean_z_diff")
    fig, ax = plt.subplots(figsize=(16 / 3, 9 / 3), dpi=300)
    yy = np.arange(len(P))
    cols = [ORANGE if sig < 0.05 else (GREY if t else BLUE) for sig, t in zip(P["holm_p"], P["overlaps_failure_definition"])]
    ax.barh(yy, P["mean_z_diff"], color=cols, height=0.62)
    ax.errorbar(P["mean_z_diff"], yy, xerr=[P["mean_z_diff"] - P["ci_low"], P["ci_high"] - P["mean_z_diff"]],
                fmt="none", ecolor=INK, elinewidth=0.6, capsize=1.5)
    ax.axvline(0, color=SLATE, lw=0.6)
    ax.set_yticks(yy)
    ax.set_yticklabels([f"{f}  (AUROC {au:.2f})" for f, au in zip(P["feature"], P["mean_auroc"])], fontsize=6)
    ax.tick_params(axis="x", labelsize=6)
    lo = np.nanmin(P["ci_low"].values)
    hi = np.nanmax(P["ci_high"].values)
    pad = 0.05 * (hi - lo)
    ax.set_xlim(lo - pad, hi + pad)
    ax.set_xlabel("Failure minus calm, within-person z (mean and 95% CI over participants)", fontsize=6)
    nsig = int((S["holm_p"] < 0.05).sum())
    sig = S[S["holm_p"] < 0.05]
    if len(sig) and sig["overlaps_failure_definition"].all():
        ttl = f"Only task-progress features ({nsig} of {len(S)}) differ between failure and calm windows"
    else:
        ttl = f"{nsig} of {len(S)} extra features differ between failure and calm windows (Holm)"
    fig.suptitle(ttl, fontsize=8, x=0.02, ha="left", color=INK)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=ORANGE, label="Holm p < 0.05 (here all task features)"), Patch(color=BLUE, label="not significant"),
                       Patch(color=GREY, label="task feature, n.s. (overlaps failure definition)")],
              fontsize=5.5, frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "B2_features.png"), dpi=300, facecolor="white")
    print("font:", fam)
    show = S.copy()
    for c in ["mean_z_diff", "ci_low", "ci_high", "median_z_diff", "rank_biserial_r", "mean_auroc", "sd_auroc"]:
        show[c] = show[c].round(2)
    for c in ["wilcoxon_p", "holm_p"]:
        show[c] = show[c].map(lambda v: f"{v:.3g}")
    print(show.to_string(index=False))


if __name__ == "__main__":
    main()
