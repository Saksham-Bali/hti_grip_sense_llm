"""End-term analysis, step 3: robustness checks behind the headline results.

    python analysis/final/checks.py          (after build_tables.py, nlp_text.py and analyze.py)

G2  chatting-vs-coding: is detection only telling chat activity from coding?
G3  per-failure signal change vs the person's own frustration rating (repeated-measures correlation)
G4  text as an extra modality inside the trained model, and how far text alone goes
Writes analysis/final_out/checks.json and fig_text_vs_sensors.png.
"""
from __future__ import annotations

import csv
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[2]
SESS = ROOT / "data" / "sessions"
OUT = ROOT / "analysis" / "final_out"
NLP = ROOT / "analysis" / "nlp_out" / "messages.csv"
SCREEN_W, EDITOR_FRAC = 1920.0, 0.55
RNG = np.random.default_rng(11)

import sys  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze as A  # noqa: E402  (feature groups, bootstrap helper)


def sessions():
    return {d.name[:3]: d for d in sorted(SESS.glob("P[0-9][0-9]_*")) if (d / "merged_windows.csv").exists()}


def load_json_csv(p):
    out = []
    with open(p, encoding="utf-8") as f:
        r = csv.reader(f)
        next(r, None)
        for row in r:
            try:
                j = json.loads(row[1])
            except Exception:  # noqa: BLE001
                continue
            j["_t"] = float(row[0])
            out.append(j)
    return out


def activity_columns(W):
    """Per 2-s window: chat keystrokes, chat messages sent, clicks, and share of valid on-screen gaze on the chat pane."""
    cols = {"chat_keys": [], "chat_sent": [], "any_input": [], "chat_gaze": []}
    keys = []
    for pid, d in sessions().items():
        w = W[W.participant == pid]
        t0 = w.lsl_t.values
        inter = load_json_csv(d / "GripSense-Interaction.csv")
        ck = np.array([e["_t"] for e in inter if e.get("event") == "keydown" and e.get("source") == "chat"])
        cs = np.array([e["_t"] for e in inter if e.get("event") == "chat_sent"])
        anyin = np.array([e["_t"] for e in inter if e.get("event") in ("keydown", "click", "mouse_move", "wheel")])
        def count(ts, lo, hi):
            return np.searchsorted(ts, hi) - np.searchsorted(ts, lo) if len(ts) else np.zeros(len(lo), int)
        ck.sort(); cs.sort(); anyin.sort()
        cols["chat_keys"] += list(count(ck, t0 - 8, t0 + 2))          # trailing 10 s
        cols["chat_sent"] += list(count(cs, t0 - 8, t0 + 2))
        cols["any_input"] += list(count(anyin, t0, t0 + 2))
        g = pd.read_csv(d / "gaze_aligned.csv", usecols=["lsl_timestamp", "x_px", "valid"]) if (d / "gaze_aligned.csv").exists() else None
        if g is None:
            cols["chat_gaze"] += [np.nan] * len(w)
        else:
            gt = g.lsl_timestamp.values
            onchat = ((g.valid >= 0.5) & (g.x_px > SCREEN_W * EDITOR_FRAC) & (g.x_px <= SCREEN_W)).values
            valid = ((g.valid >= 0.5) & (g.x_px >= 0) & (g.x_px <= SCREEN_W)).values
            a = np.searchsorted(gt, t0)
            b = np.searchsorted(gt, t0 + 2)
            cv = np.r_[0, np.cumsum(onchat)]
            vv = np.r_[0, np.cumsum(valid)]
            n = vv[b] - vv[a]
            cols["chat_gaze"] += list(np.where(n > 10, (cv[b] - cv[a]) / np.maximum(n, 1), np.nan))
        keys += list(w.index)
    for k, v in cols.items():
        W.loc[keys, k] = v
    return W


def auc_per_person(D, score):
    per = {}
    for p, g in D.groupby("participant"):
        g = g[g[score].notna()]
        if len(g) > 10 and g.label.nunique() == 2:
            per[p] = roc_auc_score(g.label, g[score])
    v = list(per.values())
    return dict(auroc_mean=float(np.mean(v)) if v else None, auroc_ci95=A.boot_ci(v), n=len(v),
                failure_windows=int((D.label == 1).sum()), calm_windows=int((D.label == 0).sum()))


def lopo_rf(D, feats):
    X, y = D[feats].fillna(0).values, D.label.values.astype(int)
    pred = np.full(len(D), np.nan)
    for p in D.participant.unique():
        te = (D.participant == p).values
        pred[te] = A.model("RF").fit(X[~te], y[~te]).predict_proba(X[te])[:, 1]
    return pred


def rmcorr(df, x, y):
    d = df[["participant", x, y]].dropna()
    d = d[d.groupby("participant")[x].transform("count") >= 2]
    if len(d) < 8:
        return None
    xc = d[x] - d.groupby("participant")[x].transform("mean")
    yc = d[y] - d.groupby("participant")[y].transform("mean")
    k = d.participant.nunique()
    r = float(np.corrcoef(xc, yc)[0, 1]) if xc.std() > 0 and yc.std() > 0 else np.nan
    dof = len(d) - k - 1
    t = r * np.sqrt(dof / max(1e-9, 1 - r ** 2)) if np.isfinite(r) else np.nan
    p = float(2 * stats.t.sf(abs(t), dof)) if np.isfinite(t) else np.nan
    return dict(r=r, p=p, failures=int(len(d)), participants=int(k))


def main():
    S = {}
    W = pd.read_csv(OUT / "windows_all.csv")
    P = pd.read_csv(OUT / "detection_predictions.csv")
    E = pd.read_pickle(OUT / "episodes_all.pkl")
    for c in ("onset_t", "res_t", "close_t", "trig_t", "first_press_t"):
        E[c] = pd.to_numeric(E[c], errors="coerce")
    W = activity_columns(W)
    P["lsl_t"] = P.lsl_t.round(3)
    W["lsl_t"] = W.lsl_t.round(3)
    D = P.merge(W, on=["participant", "lsl_t"], how="left", suffixes=("", "_w"))
    D["label"] = D.label.astype(int)

    # ---------------- G2: chatting vs coding
    chat_active = (D.chat_keys > 0) | (D.chat_sent > 0) | (D.chat_gaze >= 0.5)
    quiet = D.any_input == 0
    g2 = {"all_windows": auc_per_person(D, "pred_best"),
          "chat_active_windows_only": auc_per_person(D[chat_active], "pred_best"),
          "windows_with_no_input": auc_per_person(D[quiet], "pred_best"),
          "share_chat_active": {"failure": float(chat_active[D.label == 1].mean()),
                                "calm": float(chat_active[D.label == 0].mean())}}
    phys = A.expand(["hr_z", "pulse_amp_z", "pupil_mm_z", "motion_z"])
    act_cols = ["keys_per_s_z", "delete_per_s_z", "mouse_px_per_s_z", "clicks_z", "gaze_onscreen_frac_z", "code_chat_switches_z"]
    D["chat_keys_f"], D["chat_sent_f"], D["chat_gaze_f"] = D.chat_keys, D.chat_sent, D.chat_gaze.fillna(0)
    act = A.expand(act_cols) + ["chat_keys_f", "chat_sent_f", "chat_gaze_f"]
    D["pred_phys"] = lopo_rf(D, phys)
    D["pred_act"] = lopo_rf(D, act)
    g2["physiology_only_model"] = auc_per_person(D, "pred_phys")
    g2["activity_only_model"] = auc_per_person(D, "pred_act")
    g2["physiology_only_chat_active"] = auc_per_person(D[chat_active], "pred_phys")
    S["G2_chat_vs_coding"] = g2

    # ---------------- G3: per-failure change vs own rating
    rows = []
    for _, e in E[E.frustration.notna()].iterrows():
        end = e.res_t if np.isfinite(e.res_t) else e.close_t
        if not np.isfinite(end):
            continue
        w = W[(W.participant == e.participant)]
        dur = w[(w.lsl_t >= e.onset_t) & (w.lsl_t < end)]
        pre = w[(w.lsl_t >= e.onset_t - 30) & (w.lsl_t < e.onset_t)]
        r = dict(participant=e.participant, frustration=e.frustration, trust=e.trust, repair=e.repair)
        for c in ("hr_z", "pupil_mm_z", "keys_per_s_z", "mouse_px_per_s_z"):
            r[c + "_change"] = dur[c].mean() - pre[c].mean() if dur[c].notna().sum() >= 3 and pre[c].notna().sum() >= 3 else np.nan
        pp = D[(D.participant == e.participant) & (D.lsl_t >= e.onset_t) & (D.lsl_t < end)]
        r["model_prob"] = pp.pred_best.mean() if len(pp) else np.nan
        r["duration_s"] = end - e.onset_t
        rows.append(r)
    R = pd.DataFrame(rows)
    S["G3_rating_vs_signals"] = {c: rmcorr(R, c, "frustration") for c in
                                 ["hr_z_change", "pupil_mm_z_change", "keys_per_s_z_change", "mouse_px_per_s_z_change",
                                  "model_prob", "duration_s"]}
    S["G3_rating_vs_signals"]["n_rated_failures"] = int(len(R))

    # ---------------- G4: text
    M = pd.read_csv(NLP)
    M = M.sort_values("t")
    calm_thr = float(M[M.context == "calm"].text_frus.quantile(0.9))
    M["flag"] = (M.keyword_hits > 0) | (M.text_frus >= calm_thr)
    calm_flag_rate = float(M[M.context == "calm"].flag.mean())
    # (a) text inside the model
    for col in ("txt_frus", "txt_kw", "txt_has", "txt_n60", "txt_since"):
        D[col] = 0.0
    for p, g in D.groupby("participant"):
        mm = M[M.participant == p]
        if mm.empty:
            continue
        tt = mm.t.values
        end = g.lsl_t.values + 2.0
        idx = np.searchsorted(tt, end, side="left") - 1
        ok = idx >= 0
        since = np.where(ok, end - tt[np.clip(idx, 0, None)], 999.0)
        recent = ok & (since <= 20)
        D.loc[g.index, "txt_frus"] = np.where(recent, mm.text_frus.values[np.clip(idx, 0, None)], 0.0)
        D.loc[g.index, "txt_kw"] = np.where(recent, (mm.keyword_hits.values[np.clip(idx, 0, None)] > 0).astype(float), 0.0)
        D.loc[g.index, "txt_has"] = recent.astype(float)
        D.loc[g.index, "txt_n60"] = np.searchsorted(tt, end) - np.searchsorted(tt, end - 60)
        D.loc[g.index, "txt_since"] = np.minimum(since, 120.0)
    sensor = []
    for cols in A.GROUPS.values():
        sensor += A.expand(cols)
    D["pred_sensor_rf"] = D.pred_best
    D["pred_sensor_text"] = lopo_rf(D, sensor + ["txt_frus", "txt_kw", "txt_has", "txt_n60", "txt_since"])
    D["pred_sensor_textcontent"] = lopo_rf(D, sensor + ["txt_frus", "txt_kw"])
    D["pred_text_only"] = lopo_rf(D, ["txt_frus", "txt_kw", "txt_has", "txt_n60", "txt_since"])
    g4a = {"sensors_only": auc_per_person(D, "pred_sensor_rf"),
           "sensors_plus_text_all_features": auc_per_person(D, "pred_sensor_text"),
           "sensors_plus_text_content_only": auc_per_person(D, "pred_sensor_textcontent"),
           "text_features_only_all_windows": auc_per_person(D, "pred_text_only")}
    # (b) how far text alone goes, per failure
    thr_rows = []
    Dp = D.sort_values(["participant", "lsl_t"])
    for p, g in Dp.groupby("participant"):
        s = g.pred_best.rolling(5, min_periods=1).mean()
        thr = np.percentile(s[g.label == 0], 95) if (g.label == 0).sum() > 20 else np.nan
        for _, e in E[E.participant == p].iterrows():
            end = e.res_t if np.isfinite(e.res_t) else (e.close_t if np.isfinite(e.close_t) else np.inf)
            mm = M[(M.participant == p) & (M.t >= e.onset_t) & (M.t < end)]
            win = g[(g.lsl_t >= e.onset_t) & (g.lsl_t < end)]
            hit = win.lsl_t[(s.loc[win.index] > thr).values] if np.isfinite(thr) else pd.Series(dtype=float)
            tflag = mm[mm.flag]
            rel = lambda x: float(x - e.onset_t) if pd.notna(x) and np.isfinite(x) else np.nan  # noqa: E731
            thr_rows.append(dict(participant=p, task=e.task, episode=e.episode, repair=e.repair,
                                 trig_source=e.trig_source, t2_s=rel(e.t2_t), trig_s=rel(e.trig_t), res_s=rel(e.res_t),
                                 frustration=e.frustration,
                                 n_msgs=len(mm), text_flag=len(tflag) > 0, sensor_flag=len(hit) > 0,
                                 text_t=float(tflag.t.iloc[0] - e.onset_t) if len(tflag) else np.nan,
                                 sensor_t=float(hit.iloc[0] - e.onset_t) if len(hit) else np.nan))
    T = pd.DataFrame(thr_rows)
    hi = T[T.frustration >= 4]
    both = T.dropna(subset=["text_t", "sensor_t"])
    g4b = dict(failures=int(len(T)), text_flag_threshold=calm_thr, calm_messages_flagged_pct=100 * calm_flag_rate,
               no_message_pct=float(100 * (T.n_msgs == 0).mean()),
               text_flagged_pct=float(100 * T.text_flag.mean()), sensor_flagged_pct=float(100 * T.sensor_flag.mean()),
               either_pct=float(100 * (T.text_flag | T.sensor_flag).mean()),
               high_frustration_failures=int(len(hi)),
               high_text_flagged_pct=float(100 * hi.text_flag.mean()) if len(hi) else None,
               high_sensor_flagged_pct=float(100 * hi.sensor_flag.mean()) if len(hi) else None,
               high_either_pct=float(100 * (hi.text_flag | hi.sensor_flag).mean()) if len(hi) else None,
               both_flagged=int(len(both)),
               text_first_pct=float(100 * (both.text_t < both.sensor_t).mean()) if len(both) else None,
               median_text_s=float(T.text_t.median()), median_sensor_s=float(T.sensor_t.median()))
    S["G4_text"] = {"in_model": g4a, "alone_per_failure": g4b}
    T.to_csv(OUT / "text_vs_sensor_failures.csv", index=False)
    R.to_csv(OUT / "rating_vs_signals.csv", index=False)

    # figure: share of failures flagged
    import matplotlib.pyplot as plt
    labels = ["Text only\n(no hardware)", "Sensors", "Text or sensors"]
    vals = [g4b["text_flagged_pct"], g4b["sensor_flagged_pct"], g4b["either_pct"]]
    fig, ax = plt.subplots(figsize=(6.2, 3.2))
    ax.bar(range(3), vals, color=[A.SLATE, A.BLUE, A.ORANGE], width=0.6)
    for i, v in enumerate(vals):
        ax.text(i, v + 2, f"{v:.0f}%", ha="center", fontsize=14, color=A.INK, fontweight="bold")
    ax.set_xticks(range(3)); ax.set_xticklabels(labels); ax.set_ylim(0, 110); ax.set_ylabel("failures flagged (%)")
    fig.savefig(OUT / "fig_text_vs_sensors.png", dpi=250, transparent=True)
    plt.close(fig)

    def clean(o):
        if isinstance(o, dict):
            return {k: clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [clean(v) for v in o]
        if isinstance(o, (float, np.floating)):
            return None if not np.isfinite(o) else round(float(o), 3)
        if isinstance(o, (np.integer,)):
            return int(o)
        return o
    (OUT / "checks.json").write_text(json.dumps(clean(S), indent=1))
    print(json.dumps(clean(S), indent=1))


if __name__ == "__main__":
    main()
