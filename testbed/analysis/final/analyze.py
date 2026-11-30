"""End-term analysis, step 2: statistics, detection models and figures.

    python analysis/final/build_tables.py     # first
    python analysis/nlp_text.py               # optional: text scores for the text and fusion results
    python analysis/final/analyze.py

Writes analysis/final_out/: summary.json, rq2_repair.csv, detection_results.csv, detection_predictions.csv,
fig_*.png. CPU only, about 2-4 minutes.
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from scipy import stats  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "analysis" / "final_out"
NLP = ROOT / "analysis" / "nlp_out" / "messages.csv"
EXTRA = OUT / "features_extra.csv"          # optional: behaviour + gaze features from extra_features.py
RNG = np.random.default_rng(7)

# ---------------------------------------------------------------- style (deck palette)
INK, SLATE, BLUE, LBLUE, ORANGE, GREY = "#1B2430", "#465061", "#2A5A8C", "#9DB4CF", "#A34F1C", "#8A93A3"
FONT_DIR = Path(__import__("os").environ.get("FONT_DIR", ROOT / "analysis" / "fonts"))
for f in FONT_DIR.glob("*.ttf") if FONT_DIR.exists() else []:
    font_manager.fontManager.addfont(str(f))
plt.rcParams.update({"font.family": ["IBM Plex Sans", "DejaVu Sans"], "font.size": 12, "axes.edgecolor": GREY,
                     "axes.labelcolor": SLATE, "xtick.color": SLATE, "ytick.color": SLATE, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titleweight": "semibold", "axes.titlesize": 13,
                     "axes.titlecolor": INK, "savefig.dpi": 300, "savefig.bbox": "tight"})

GROUPS = {
    "Heart rate (PPG)": ["hr_z", "pulse_amp_z"],
    "Pupil": ["pupil_mm_z"],
    "Gaze location": ["gaze_valid_frac_z", "gaze_onscreen_frac_z", "code_chat_switches_z"],
    "Keyboard + mouse": ["keys_per_s_z", "delete_per_s_z", "mouse_px_per_s_z", "clicks_z"],
    "Wrist motion": ["motion_z"],
}


def expand(cols):
    out = []
    for c in cols:
        out += [c, c + "_r20", c + "_slope"]
    return out


def boot_ci(vals, fn=np.mean, n=2000):
    v = np.asarray([x for x in vals if np.isfinite(x)])
    if len(v) < 3:
        return [np.nan, np.nan]
    bs = [fn(RNG.choice(v, len(v))) for _ in range(n)]
    return [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def r3(x):
    return None if x is None or not np.isfinite(x) else round(float(x), 3)


# ---------------------------------------------------------------- RQ2 / manipulation
def window_mean(W, pid, a, b, col):
    w = W[(W.participant == pid) & (W.lsl_t >= a) & (W.lsl_t < b)][col]
    return w.mean() if w.notna().sum() >= 2 else np.nan


def add_physio(E, W):
    for col, name in (("hr_z", "hr"), ("pupil_mm_z", "pupil"), ("keys_per_s_z", "keys")):
        pre, post, fail = [], [], []
        for _, e in E.iterrows():
            if not np.isfinite(e.res_t):
                pre.append(np.nan); post.append(np.nan); fail.append(np.nan)
                continue
            pre.append(window_mean(W, e.participant, e.res_t - 30, e.res_t, col))
            post.append(window_mean(W, e.participant, e.res_t + 10, e.res_t + 60, col))
            fail.append(window_mean(W, e.participant, e.onset_t, e.res_t, col))
        E[f"{name}_pre_code"], E[f"{name}_post_code"], E[f"{name}_during"] = pre, post, fail
        E[f"{name}_recovery"] = E[f"{name}_post_code"] - E[f"{name}_pre_code"]
    return E


def paired(E, col, lower_is_better=True):
    g = E.groupby(["participant", "repair"])[col].median().unstack()
    g = g.dropna()
    if len(g) < 5 or True not in g.columns or False not in g.columns:
        return None
    d = (g[True] - g[False]).values
    try:
        p = float(stats.wilcoxon(g[True], g[False]).pvalue)
    except ValueError:
        p = np.nan
    n_better = int((d < 0).sum() if lower_is_better else (d > 0).sum())
    # matched-pairs rank-biserial correlation
    rk = stats.rankdata(np.abs(d[d != 0]))
    rrb = float((rk[d[d != 0] > 0].sum() - rk[d[d != 0] < 0].sum()) / rk.sum()) if len(rk) else np.nan
    return dict(outcome=col, n=int(len(g)), repair_median=float(np.median(g[True])),
                no_repair_median=float(np.median(g[False])), median_diff=float(np.median(d)),
                ci95=boot_ci(d, np.median), wilcoxon_p=p, rank_biserial=rrb, n_better_with_repair=n_better)


def mixed(E, col):
    try:
        import statsmodels.formula.api as smf
        d = E[["participant", "repair", "task_index", "episode", col]].dropna().copy()
        d["repair"] = d.repair.astype(int)
        m = smf.mixedlm(f"{col} ~ repair + task_index + C(episode)", d, groups=d["participant"]).fit(reml=True)
        return dict(coef=float(m.params["repair"]), p=float(m.pvalues["repair"]),
                    ci95=[float(x) for x in m.conf_int().loc["repair"]], n=int(len(d)))
    except Exception as ex:  # noqa: BLE001
        return dict(error=str(ex)[:120])


# ---------------------------------------------------------------- detection
def model(kind):
    if kind == "LR":
        return make_pipeline(StandardScaler(), LogisticRegression(C=0.3, class_weight="balanced", max_iter=3000))
    if kind == "RF":
        return RandomForestClassifier(n_estimators=200, min_samples_leaf=20, class_weight="balanced_subsample",
                                      n_jobs=-1, random_state=7)
    return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15,
                                          min_samples_leaf=40, class_weight="balanced", random_state=7)


def auc_safe(y, p):
    return roc_auc_score(y, p) if len(np.unique(y)) == 2 else np.nan


def lopo(D, feats, kind):
    X = D[feats].fillna(0).values
    y = D.label.values.astype(int)
    pred = np.full(len(D), np.nan)
    for p in D.participant.unique():
        te = (D.participant == p).values
        m = model(kind).fit(X[~te], y[~te])
        pred[te] = m.predict_proba(X[te])[:, 1]
    per = {p: auc_safe(y[(D.participant == p).values], pred[(D.participant == p).values]) for p in D.participant.unique()}
    pa = [v for v in per.values() if np.isfinite(v)]
    return pred, dict(auroc_mean=float(np.mean(pa)), auroc_ci95=boot_ci(pa), auroc_pooled=float(roc_auc_score(y, pred)),
                      bal_acc=float(balanced_accuracy_score(y, pred >= 0.5)),
                      macro_f1=float(f1_score(y, pred >= 0.5, average="macro")), per_participant=per)


def within_person(D, feats, kind):
    res = {}
    for p, g in D.groupby("participant"):
        a = []
        for tr_i, te_i in ((1, 2), (2, 1)):
            tr, te = g[g.task_index == tr_i], g[g.task_index == te_i]
            if tr.label.nunique() < 2 or te.label.nunique() < 2 or len(tr) < 40:
                continue
            m = model(kind).fit(tr[feats].fillna(0).values, tr.label.values.astype(int))
            a.append(auc_safe(te.label.values, m.predict_proba(te[feats].fillna(0).values)[:, 1]))
        if a:
            res[p] = float(np.nanmean(a))
    pa = list(res.values())
    return dict(auroc_mean=float(np.mean(pa)) if pa else np.nan, auroc_ci95=boot_ci(pa), n=len(pa), per_participant=res)


def per_person_auc(D, score_col):
    per = {}
    for p, g in D.groupby("participant"):
        s = g[score_col]
        ok = s.notna()
        if ok.sum() > 10 and g.label[ok].nunique() == 2:
            per[p] = auc_safe(g.label[ok].values, s[ok].values)
    pa = [v for v in per.values() if np.isfinite(v)]
    return dict(auroc_mean=float(np.mean(pa)) if pa else np.nan, auroc_ci95=boot_ci(pa), n=len(pa))


def text_scores(D):
    """Latest participant message in the trailing 20 s of each window: pretrained text frustration score."""
    if not NLP.exists():
        return D
    m = pd.read_csv(NLP)[["participant", "t", "text_frus", "keyword_hits"]].sort_values("t")
    D = D.copy()
    D["text_frus"] = np.nan
    D["text_kw"] = np.nan
    for p, g in D.groupby("participant"):
        mm = m[m.participant == p]
        if mm.empty:
            continue
        idx = np.searchsorted(mm.t.values, g.lsl_t.values + 2.0, side="left") - 1
        ok = idx >= 0
        tt = np.where(ok, mm.t.values[np.clip(idx, 0, None)], -np.inf)
        recent = ok & (g.lsl_t.values + 2.0 - tt <= 20.0)
        D.loc[g.index[recent], "text_frus"] = mm.text_frus.values[idx[recent]]
        D.loc[g.index[recent], "text_kw"] = (mm.keyword_hits.values[idx[recent]] > 0).astype(float)
    return D


def operating_point(D, pred, E):
    """Per person: threshold = 95th percentile of the smoothed score in their own calm windows (a short calibration).
    Count failures caught before correct code, latency from onset, and lead over the first complaint / key press."""
    D = D.assign(p=pred).sort_values(["participant", "lsl_t"])
    rows, fa = [], []
    for p, g in D.groupby("participant"):
        s = g.p.rolling(5, min_periods=1).mean()
        thr = np.percentile(s[g.label == 0], 95) if (g.label == 0).sum() > 20 else np.nan
        if not np.isfinite(thr):
            continue
        calm_min = (g.label == 0).sum() * 2 / 60
        above = (s > thr) & (g.label == 0)
        fa.append(((above & ~above.shift(fill_value=False)).sum()) / calm_min * 10 if calm_min else np.nan)
        for _, e in E[E.participant == p].iterrows():
            end = e.res_t if np.isfinite(e.res_t) else (e.close_t if np.isfinite(e.close_t) else np.inf)
            win = g[(g.lsl_t >= e.onset_t) & (g.lsl_t < end)]
            hit = win.lsl_t[(s.loc[win.index] > thr).values]
            det = float(hit.iloc[0]) if len(hit) else np.nan
            cues = [x for x in (e.trig_t if e.trig_source in ("explicit_text", "explicit_thumb") else np.nan,
                                e.first_press_t) if np.isfinite(x)]
            first_cue = min(cues) if cues else np.nan
            rows.append(dict(participant=p, episode=e.episode, detected=np.isfinite(det),
                             latency_s=det - e.onset_t if np.isfinite(det) else np.nan,
                             lead_over_first_cue_s=first_cue - det if np.isfinite(det) and np.isfinite(first_cue) else np.nan,
                             has_cue=np.isfinite(first_cue)))
    R = pd.DataFrame(rows)
    withcue = R[R.has_cue & R.detected]
    return dict(failures=int(len(R)), caught_pct=float(100 * R.detected.mean()),
                median_latency_s=float(R.latency_s.median()),
                caught_before_first_cue_pct=float(100 * (withcue.lead_over_first_cue_s > 0).mean()) if len(withcue) else np.nan,
                median_lead_s=float(withcue.lead_over_first_cue_s.median()) if len(withcue) else np.nan,
                false_alarms_per_10min_calm=float(np.nanmedian(fa)))


# ---------------------------------------------------------------- figures
def fig_manip(E, path):
    fr = E.frustration.dropna().astype(int).value_counts().reindex(range(1, 6), fill_value=0)
    tr = E.trust.dropna().astype(int).value_counts().reindex(range(1, 6), fill_value=0)
    fig, ax = plt.subplots(1, 2, figsize=(8, 3.2), sharey=True)
    for a, s, c, t in ((ax[0], fr, ORANGE, "Frustration after each failure"), (ax[1], tr, BLUE, "Trust after each failure")):
        a.bar(s.index, s.values, color=c, width=0.7)
        a.set_title(t, loc="left")
        a.set_xticks(range(1, 6))
        a.set_xlabel("rating (1 = low, 5 = high)")
    ax[0].set_ylabel("failures")
    fig.savefig(path)
    plt.close(fig)


def eventlocked(E, W, align, cols, lo, hi, split=None):
    out = {}
    for col in cols:
        rows = []
        for _, e in E.iterrows():
            t0 = e[align]
            if not np.isfinite(t0):
                continue
            g = W[(W.participant == e.participant) & (W.lsl_t >= t0 + lo) & (W.lsl_t < t0 + hi)]
            rel = ((g.lsl_t - t0) // 4 * 4).astype(int)
            for r_, v in zip(rel, g[col]):
                if np.isfinite(v):
                    rows.append((e.participant, e.repair if split else 0, r_, v))
        R = pd.DataFrame(rows, columns=["participant", "grp", "rel", "v"])
        P = R.groupby(["grp", "participant", "rel"]).v.mean().reset_index()
        S = P.groupby(["grp", "rel"]).v.agg(["mean", "sem", "count"]).reset_index()
        out[col] = S[S["count"] >= 5]
    return out


def fig_eventlocked(E, W, path):
    cols = [("hr_z", "Heart rate"), ("pupil_mm_z", "Pupil size"), ("keys_per_s_z", "Typing")]
    S = eventlocked(E, W, "onset_t", [c for c, _ in cols], -30, 122)
    t2 = (E.t2_t - E.onset_t).median()
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.2), sharex=True)
    for a, (c, name) in zip(ax, cols):
        s = S[c]
        a.axhline(0, color=GREY, lw=0.8)
        a.axvline(0, color=INK, lw=1)
        a.axvline(t2, color=ORANGE, lw=1, ls="--")
        a.fill_between(s.rel + 2, s["mean"] - s["sem"], s["mean"] + s["sem"], color=LBLUE, alpha=0.5, lw=0)
        a.plot(s.rel + 2, s["mean"], color=BLUE, lw=2)
        a.set_title(name, loc="left")
        a.set_xlabel("seconds from failure start")
    ax[0].set_ylabel("z vs own baseline (mean ± SE)")
    ax[2].text(t2 + 3, ax[2].get_ylim()[1] * 0.85, "2nd wrong reply\n(median)", color=ORANGE, fontsize=10)
    fig.savefig(path)
    plt.close(fig)


def fig_recovery(E, W, path):
    cols = [("hr_z", "Heart rate"), ("pupil_mm_z", "Pupil size")]
    S = eventlocked(E, W, "res_t", [c for c, _ in cols], -40, 92, split=True)
    fig, ax = plt.subplots(1, 2, figsize=(8.5, 3.2), sharex=True)
    for a, (c, name) in zip(ax, cols):
        a.axhline(0, color=GREY, lw=0.8)
        a.axvline(0, color=INK, lw=1)
        for grp, col, lab in ((True, ORANGE, "repair"), (False, BLUE, "no repair")):
            s = S[c][S[c].grp == grp]
            a.fill_between(s.rel + 2, s["mean"] - s["sem"], s["mean"] + s["sem"], color=col, alpha=0.15, lw=0)
            a.plot(s.rel + 2, s["mean"], color=col, lw=2, label=lab)
        a.set_title(name, loc="left")
        a.set_xlabel("seconds from correct code")
    ax[0].set_ylabel("z vs own baseline")
    ax[0].legend(frameon=False, fontsize=10)
    fig.savefig(path)
    plt.close(fig)


def fig_repair(E, path):
    panels = [("time_to_code_s", "Time to correct code (s)"), ("frustration", "Frustration rating (1-5)"),
              ("code_to_pass_s", "Correct code to test passing (s)")]
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.4))
    for a, (c, name) in zip(ax, panels):
        g = E.groupby(["participant", "repair"])[c].median().unstack().dropna()
        for _, r in g.iterrows():
            a.plot([0, 1], [r[False], r[True]], color=LBLUE, lw=1, marker="o", ms=4)
        a.plot([0, 1], [g[False].median(), g[True].median()], color=ORANGE, lw=3, marker="o", ms=7)
        a.set_xticks([0, 1])
        a.set_xticklabels(["no repair", "repair"])
        a.set_xlim(-0.3, 1.3)
        a.set_title(name, loc="left")
    fig.savefig(path)
    plt.close(fig)


def fig_detection(res, path):
    items = [(k, v) for k, v in res.items() if np.isfinite(v["auroc_mean"])]
    fig, ax = plt.subplots(figsize=(8, 0.42 * len(items) + 1))
    for i, (k, v) in enumerate(items[::-1]):
        col = ORANGE if v.get("highlight") else (BLUE if v.get("kind") == "sensor" else SLATE)
        ax.barh(i, v["auroc_mean"] - 0.5, left=0.5, color=col, height=0.6)
        lo, hi = v["auroc_ci95"]
        if np.isfinite(lo):
            ax.plot([lo, hi], [i, i], color=INK, lw=1)
        ax.text(max(v["auroc_mean"], hi if np.isfinite(hi) else 0) + 0.01, i, f"{v['auroc_mean']:.2f}", va="center",
                fontsize=10, color=INK)
    ax.set_yticks(range(len(items)))
    ax.set_yticklabels([k for k, _ in items[::-1]])
    ax.axvline(0.5, color=GREY, ls="--", lw=1)
    ax.set_xlim(0.4, 1.0)
    ax.set_xlabel("AUROC (0.5 = chance), mean over participants with 95% CI")
    fig.savefig(path)
    plt.close(fig)


# ---------------------------------------------------------------- main
def main() -> None:
    E = pd.read_pickle(OUT / "episodes_all.pkl")
    W = pd.read_csv(OUT / "windows_all.csv")
    for c in ("onset_t", "trig_t", "res_t", "close_t", "first_press_t", "pass_t", "t2_t"):
        E[c] = pd.to_numeric(E[c], errors="coerce")
    E = add_physio(E, W)
    S = {"participants": int(W.participant.nunique()), "failures": int(len(E)),
         "repair_failures": int(E.repair.sum()), "windows": int(len(W)),
         "task_minutes": round(float((W.phase == "task").sum() * 2 / 60), 1),
         "failure_windows": int(W.failure.sum()), "calm_windows": int(W.calm.sum())}

    # manipulation check
    fr = E.frustration.dropna()
    S["manipulation"] = dict(rated=int(len(fr)), frustration_4_5_pct=round(100 * (fr >= 4).mean(), 1),
                             frustration_3plus_pct=round(100 * (fr >= 3).mean(), 1),
                             frustration_median=float(fr.median()), trust_median=float(E.trust.median()),
                             trust_1_2_pct=round(100 * (E.trust.dropna() <= 2).mean(), 1),
                             triggers=E.trig_source.fillna("none").value_counts().to_dict())
    fig_manip(E, OUT / "fig_manipulation.png")
    fig_eventlocked(E, W, OUT / "fig_eventlocked.png")

    # RQ2: repair vs no repair, within person (current protocol, both conditions)
    R = E[(E.protocol == "current")]
    rows = []
    for col, lower in (("time_to_code_s", True), ("n_wrong", True), ("frustration", True), ("trust", False),
                       ("code_to_pass_s", True), ("hr_post_code", True), ("hr_recovery", True),
                       ("pupil_post_code", True), ("pupil_recovery", True), ("wrong_applies", True)):
        r = paired(R, col, lower)
        if r:
            r["mixed_model"] = mixed(R, col)
            rows.append(r)
    S["rq2"] = rows
    pd.DataFrame(rows).to_csv(OUT / "rq2_repair.csv", index=False)
    S["rq2_with_P01"] = [paired(E, c, lo) for c, lo in (("time_to_code_s", True), ("frustration", True))]
    fig_repair(R, OUT / "fig_repair.png")
    fig_recovery(R, W, OUT / "fig_recovery.png")
    S["resolved_pct"] = round(100 * E.res_t.notna().mean(), 1)
    S["passed_after_code_pct"] = round(100 * E[E.res_t.notna() & E.episode.isin(["F1", "F3", "F4"])].pass_t.notna().mean(), 1)

    # RQ3 (descriptive): wrong fixes applied
    S["rq3"] = dict(wrong_fix_applies_per_failure_median=float(E.wrong_applies.median()),
                    failures_with_wrong_fix_applied_pct=round(100 * (E.wrong_applies > 0).mean(), 1),
                    code_failures_with_wrong_fix_applied_pct=round(
                        100 * (E[E.episode.isin(["F1", "F3", "F4"])].wrong_applies > 0).mean(), 1),
                    code_failures=int(E.episode.isin(["F1", "F3", "F4"]).sum()))

    # RQ1: detection
    D = W[W.label.notna() & W.phase.eq("task")].copy()
    D["label"] = D.label.astype(int)
    D = D[D.participant.map(D.groupby("participant").label.nunique()) == 2]
    first = W[W.phase == "task"].groupby(["participant", "task"]).lsl_t.min().reset_index()
    first["task_index"] = first.groupby("participant").lsl_t.rank().astype(int)
    D = D.merge(first[["participant", "task", "task_index"]], on=["participant", "task"], how="left")
    if EXTRA.exists():
        X = pd.read_csv(EXTRA)
        X["lsl_t"] = X.lsl_t.round(3)
        D["lsl_t"] = D.lsl_t.round(3)
        xc = [c for c in X.columns if c not in ("participant", "lsl_t", "t_session_s")]
        D = D.merge(X[["participant", "lsl_t"] + xc], on=["participant", "lsl_t"], how="left")
        for c in xc:   # per-person robust z against calm windows
            g = D.groupby("participant")[c]
            med = D[D.label == 0].groupby("participant")[c].transform("median") if False else None
            base = D[D.label == 0].groupby("participant")[c].agg(["median", lambda s: (s - s.median()).abs().median() * 1.4826])
            base.columns = ["med", "mad"]
            D = D.join(base, on="participant")
            D[c + "_z"] = ((D[c] - D.med) / D.mad.replace(0, np.nan)).clip(-10, 10)
            D = D.drop(columns=["med", "mad"])
        GROUPS["Typing rhythm + task (B2)"] = [c + "_z" for c in xc]
    S["detection_data"] = dict(participants=int(D.participant.nunique()), failure_windows=int((D.label == 1).sum()),
                               calm_windows=int((D.label == 0).sum()))
    res, preds = {}, {}
    all_feats = []
    for name, cols in GROUPS.items():
        feats = expand(cols) if "(B2)" not in name else cols
        all_feats += feats
        _, r = lopo(D, feats, "LR")
        res[name] = dict(kind="sensor", **{k: v for k, v in r.items() if k != "per_participant"})
    for kind in ("LR", "RF", "HGB"):
        pr, r = lopo(D, all_feats, kind)
        preds[kind] = pr
        res[f"All signals ({kind})"] = dict(kind="sensor", per_participant=r["per_participant"],
                                            **{k: v for k, v in r.items() if k != "per_participant"})
    best = max(("LR", "RF", "HGB"), key=lambda k: res[f"All signals ({k})"]["auroc_mean"])
    res[f"All signals ({best})"]["highlight"] = True
    wp = within_person(D, all_feats, "LR")
    res["Per-person calibrated (LR)"] = dict(kind="sensor", **{k: v for k, v in wp.items() if k != "per_participant"})
    D["live_rule"] = D.rule_fired
    lr = per_person_auc(D, "live_rule")
    res["Live threshold rule (used in study)"] = dict(kind="baseline", **lr)
    D = text_scores(D)
    if "text_frus" in D:
        cov = float(D[D.label == 1].text_frus.notna().mean())
        S["text_coverage_failure_windows_pct"] = round(100 * cov, 1)
        sub = D[D.text_frus.notna()]
        res["Text only (windows with a message)"] = dict(kind="text", **per_person_auc(sub, "text_frus"))
        D["sensor_p"] = preds[best]
        D["fused"] = np.where(D.text_frus.notna(), 0.5 * D.sensor_p + 0.5 * D.text_frus, D.sensor_p)
        res["Sensors + text (all windows)"] = dict(kind="fusion", **per_person_auc(D, "fused"))
        res["Sensors alone (same windows)"] = dict(kind="sensor", **per_person_auc(D, "sensor_p"))
    S["detection"] = {k: {kk: (r3(vv) if isinstance(vv, float) else vv) for kk, vv in v.items() if kk != "per_participant"}
                      for k, v in res.items()}
    S["detection_best_model"] = best
    S["detection_per_participant_best"] = {p: r3(v) for p, v in res[f"All signals ({best})"]["per_participant"].items()}
    pd.DataFrame([{**{"model": k}, **{kk: vv for kk, vv in v.items() if kk != "per_participant"}} for k, v in res.items()]
                 ).to_csv(OUT / "detection_results.csv", index=False)
    D.assign(pred_best=preds[best])[["participant", "lsl_t", "task", "episode", "label", "pred_best"]].to_csv(
        OUT / "detection_predictions.csv", index=False)
    S["operating_point"] = operating_point(D, preds[best], E)
    order = [k for k in res if k.startswith(("Heart", "Pupil", "Gaze", "Keyboard", "Wrist", "Typing"))]
    order += [f"All signals ({best})", "Per-person calibrated (LR)", "Live threshold rule (used in study)"]
    order += [k for k in ("Text only (windows with a message)", "Sensors + text (all windows)") if k in res]
    fig_detection({k: res[k] for k in order}, OUT / "fig_detection.png")

    (OUT / "summary.json").write_text(json.dumps(S, indent=2, default=lambda o: None if o is None else
                                                 (float(o) if isinstance(o, (np.floating, np.integer)) else str(o))))
    E.drop(columns=[c for c in E.columns if c.endswith("_t")], errors="ignore").to_csv(OUT / "episodes_all.csv",
                                                                                     index=False)
    print(json.dumps(S, indent=1, default=str)[:6000])


if __name__ == "__main__":
    main()
