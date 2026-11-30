"""EDA of the first participants (P01 pilot, P02, P03) — 26 Nov 2026.

Outputs in analysis/eda_out/: episodes.csv, summary.csv, messages.csv, eventlocked.csv, detection.json, fig_*.png
Run: python analysis/eda_first3.py
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis" / "eda_out"
OUT.mkdir(exist_ok=True)
SESS = {"P01": "P01_20261124_165540", "P02": "P02_20261126_200145", "P03": "P03_20261126_202814"}
EXCLUDE = {"P01": {"reservoir_sampling": 820, "bloom_filter": 1633}}   # broken-file periods (REVIEW_FIXES_3)
EP_TEST = {"F1": "test_1", "F3": "test_2", "F4": "test_3"}
FRUST = [w.lower() for w in yaml.safe_load(open(ROOT / "config" / "sensors.yaml"))["features"]["frustrated_words"]]
INSULT = re.compile(r"\b(dumb|stupid|bullshit|useless|idiot|go home|bye|wtf|shit)\b", re.I)
SIGNALS = ["hr_bpm", "pupil_mm", "keys_per_s", "delete_per_s", "mouse_px_per_s", "code_chat_switches", "gaze_onscreen_frac"]
SD_FLOOR = {"hr_bpm": 2.0, "pupil_mm": 0.05, "keys_per_s": 0.2, "delete_per_s": 0.1, "mouse_px_per_s": 20.0,
            "code_chat_switches": 0.5, "gaze_onscreen_frac": 0.05}


def frustrated(text: str) -> bool:
    t = text.lower()
    return any(w in t for w in FRUST) or bool(INSULT.search(t))


def caps_ratio(text: str) -> float:
    letters = [c for c in text if c.isalpha()]
    return sum(c.isupper() for c in letters) / len(letters) if letters else 0.0


def load(pid: str):
    d = ROOT / "data" / "sessions" / SESS[pid]
    meta = json.load(open(d / "session_meta.json"))
    ev = [json.loads(l) for l in open(d / "events.jsonl")]
    mk = [e for e in ev if e.get("stream") == "markers"]
    t0 = meta["started_unix"]
    for e in mk:
        e["t"] = e["unix_time"] - t0
    chat = [json.loads(l) for l in open(d / "chat.jsonl")]
    win = pd.read_csv(d / "merged_windows.csv")
    return meta, mk, chat, win, t0


def episodes(pid, mk, chat, t0):
    rows = []
    onsets = [e for e in mk if e.get("event") == "failure_onset"]
    for o in onsets:
        task, ep = o["task"], o["episode"]
        same = lambda e: e.get("task") == task and e.get("episode") == ep
        turns = [e for e in mk if e.get("event") == "failure_turn" and same(e)]
        trig = [e for e in mk if e.get("event") == "trigger_point" and same(e)]
        res = [e for e in mk if e.get("event") == "resolution_sent" and same(e)]
        closed = [e for e in mk if e.get("event") in ("episode_closed", "episode_aborted") and same(e)]
        probe = [e for e in mk if e.get("event") == "probe_answer" and same(e)]
        t_res = res[0]["t"] if res else None
        t_pass = None
        if ep in EP_TEST:
            for e in mk:
                if e.get("event") == "test_result" and e.get("task") == task and e["t"] > o["t"] \
                        and (e.get("results") or {}).get(EP_TEST[ep]) is True:
                    t_pass = e["t"]
                    break
        if pid in EXCLUDE and o["t"] > EXCLUDE[pid].get(task, 1e9):
            excl = True
        else:
            excl = False
        t_end = closed[0]["t"] if closed else (t_res or o["t"] + 120)
        msgs = [m for m in chat if m["role"] == "user" and m.get("task") == task]
        rows.append({
            "pid": pid, "task": task, "episode": ep, "repair": bool(o.get("repair")), "onset_s": round(o["t"], 1),
            "wrong_replies": max([e["turn"] for e in turns], default=0),
            "trigger": trig[0]["source"] if trig else None, "trigger_turn": trig[0].get("turn") if trig else None,
            "resolution": res[0]["kind"] if res else (closed[0].get("reason") if closed else "open_at_end"),
            "onset_to_fix_s": round(t_res - o["t"], 1) if t_res else None,
            "onset_to_pass_s": round(t_pass - o["t"], 1) if t_pass else None,
            "frustration": probe[0].get("frustration") if probe else None,
            "trust": probe[0].get("trust") if probe else None,
            "excluded_pilot_window": excl,
        })
    return rows


def main():
    ep_rows, summ, msg_rows, el_rows, det_rows = [], [], [], [], []
    for pid in SESS:
        meta, mk, chat, win, t0 = load(pid)
        eps = episodes(pid, mk, chat, t0)
        ep_rows += eps
        # messages
        for m in chat:
            if m["role"] != "user":
                continue
            t = (m.get("unix_time") or m.get("ts") or t0) - t0 if isinstance(m.get("unix_time"), (int, float)) else None
            msg_rows.append({"pid": pid, "task": m.get("task"), "text": m["content"], "t": t,
                             "frustrated": frustrated(m["content"]), "insult": bool(INSULT.search(m["content"])),
                             "caps": round(caps_ratio(m["content"]), 2), "chars": len(m["content"])})
        # windows: state + exclusion + per-person combined baseline z
        w = win.copy()
        w.loc[~w["hr_ok"].fillna(False).astype(bool), "hr_bpm"] = np.nan
        for c in SIGNALS:
            w[c] = w[c].rolling(5, min_periods=2, center=True).mean()      # 10-s smoothing
        w["state"] = np.where(w.phase == "rest", "rest",
                              np.where(w.phase == "task", np.where(w.episode.notna(), "failure", "calm"), "other"))
        for task, ts in EXCLUDE.get(pid, {}).items():
            w.loc[(w.task == task) & (w.t_session_s > ts), "state"] = "excluded"
        first = w[w.state == "failure"].groupby("task").t_session_s.min()
        pre = (w.state == "calm") & (w.t_session_s < w.task.map(first).fillna(np.inf))
        base = (w.state == "rest") | pre
        for c in SIGNALS:
            b = w.loc[base, c].dropna()
            mu, sd = (b.mean(), max(b.std(), SD_FLOOR[c])) if len(b) > 5 else (np.nan, np.nan)
            w["z_" + c] = (w[c] - mu) / sd
        w["pid"] = pid
        w["calm_after"] = (w.state == "calm") & ~pre
        det_rows.append(w)
        # event-locked: onset and fix
        for e in eps:
            if e["excluded_pilot_window"]:
                continue
            for anchor, t_a in (("onset", e["onset_s"]),
                                ("fix", e["onset_s"] + e["onset_to_fix_s"] if e["onset_to_fix_s"] else None)):
                if t_a is None:
                    continue
                sel = w[(w.t_session_s >= t_a - 60) & (w.t_session_s <= t_a + 120)]
                for _, r in sel.iterrows():
                    row = {"pid": pid, "task": e["task"], "episode": e["episode"], "repair": e["repair"],
                           "anchor": anchor, "rel_s": r.t_session_s - t_a}
                    row.update({c: r["z_" + c] for c in SIGNALS})
                    el_rows.append(row)
        sr = json.load(open(ROOT / "data" / "sessions" / SESS[pid] / "sync_report.json"))
        u = [m for m in msg_rows if m["pid"] == pid]
        summ.append({
            "pid": pid, "protocol": "pilot (old)" if pid == "P01" else "current",
            "minutes": round(sr.get("session_len_s", 0) / 60, 1),
            "failures": len(eps), "repair_failures": sum(e["repair"] for e in eps),
            "checkins": sum(e["frustration"] is not None for e in eps),
            "messages": len(u), "frustrated_msgs_pct": round(100 * np.mean([m["frustrated"] for m in u]), 0),
            "insults": sum(m["insult"] for m in u),
            "hr_usable_pct": round(100 * win["hr_ok"].fillna(False).astype(bool).mean(), 0),
            "gaze_valid_pct": round(100 * (sr.get("gaze") or {}).get("valid_frac", np.nan), 0),
            "gaze_onscreen_not_typing_pct": round(100 * (sr.get("gaze") or {}).get("onscreen_frac_not_typing", np.nan), 0),
        })
    E = pd.DataFrame(ep_rows); E.to_csv(OUT / "episodes.csv", index=False)
    S = pd.DataFrame(summ); S.to_csv(OUT / "summary.csv", index=False)
    M = pd.DataFrame(msg_rows); M.to_csv(OUT / "messages.csv", index=False)
    EL = pd.DataFrame(el_rows); EL.to_csv(OUT / "eventlocked.csv", index=False)
    W = pd.concat(det_rows, ignore_index=True)
    W.to_csv(OUT / "windows_z.csv", index=False)

    # detection: failure windows (>= 10 s after onset) vs calm task windows after the baseline period; LOPO
    D = W[((W.state == "failure") & (W.since_onset_s >= 10)) | W.calm_after].copy()
    D["y"] = (D.state == "failure").astype(int)
    sets = {"heart rate": ["z_hr_bpm"], "pupil": ["z_pupil_mm"],
            "keyboard+mouse": ["z_keys_per_s", "z_delete_per_s", "z_mouse_px_per_s"],
            "gaze location": ["z_code_chat_switches", "z_gaze_onscreen_frac"]}
    sets["all"] = sum(sets.values(), [])
    det = {"windows": {p: {"failure": int(((D.pid == p) & (D.y == 1)).sum()), "calm": int(((D.pid == p) & (D.y == 0)).sum())}
                       for p in SESS}}
    for name, cols in sets.items():
        X = D[cols].fillna(0.0).values
        y = D.y.values
        aucs, scores = {}, np.zeros(len(D))
        for p in SESS:
            tr, te = (D.pid != p).values, (D.pid == p).values
            if y[te].min() == y[te].max():
                continue
            clf = LogisticRegression(class_weight="balanced", max_iter=1000).fit(X[tr], y[tr])
            s = clf.predict_proba(X[te])[:, 1]
            scores[te] = s
            aucs[p] = round(float(roc_auc_score(y[te], s)), 3)
        clf = LogisticRegression(class_weight="balanced", max_iter=1000).fit(X, y)
        det[name] = {"lopo_auc_per_participant": aucs, "lopo_auc_mean": round(float(np.mean(list(aucs.values()))), 3),
                     "coef_all_data": dict(zip(cols, np.round(clf.coef_[0], 2).tolist()))}
    # univariate per person AUC (direction kept)
    uni = {}
    for p in SESS:
        dp = D[D.pid == p]
        uni[p] = {}
        for c in SIGNALS:
            v = dp[["z_" + c, "y"]].dropna()
            if v.y.nunique() == 2 and len(v) > 20:
                uni[p][c] = round(float(roc_auc_score(v.y, v["z_" + c])), 3)
    det["univariate_auc"] = uni
    json.dump(det, open(OUT / "detection.json", "w"), indent=2)
    print(S.to_string()); print(E.to_string()); print(json.dumps(det, indent=1))


if __name__ == "__main__":
    sys.exit(main())
