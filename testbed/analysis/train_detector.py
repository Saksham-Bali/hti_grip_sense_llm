"""Frustration detector trained after collection (spec 15). Nothing in the live testbed uses it.

    python analysis/train_detector.py [--episodes analysis/episodes.csv] [--boot 1000]

1. Windows of 20 s, step 5 s, inside every task phase. Label 1 = inside a failure episode before its resolution;
   0 = calm (>= 30 s after an episode closed and before the next onset). Windows overlapping a check-in are dropped.
2. Features by rung: 1 text/logs, 2 gaze, 3 heart rate. z-scored within participant (HR also against calm windows).
3. Logistic regression and random forest, leave-one-participant-out; AUC with a bootstrap 95% interval and the
   majority-class baseline, for rung 1, rungs 1+2, rungs 1+2+3.
4. Replay: per episode, the first time the best model's probability exceeds its threshold, written as extra
   columns to episodes.csv (with the live sensor rule's first time).
Run build_episode_table.py first.
"""
from __future__ import annotations

import argparse
import csv
import difflib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

from common import ROOT, load_session, session_dirs, task_phases  # noqa: E402

from config import sensors_config  # noqa: E402

WIN, STEP, CALM_AFTER = 20.0, 5.0, 30.0
RUNGS = {
    1: ["deletions", "rewrites", "runs", "pastes", "pauses", "mouse_speed"],
    2: ["gaze_switches", "gaze_chat_share"],
    3: ["hr_mean", "hr_z_calm"],
}


# ------------------------------------------------------------------------------------------- signal loading
def read_csv_cols(path: Path):
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        r = csv.reader(f)
        header = next(r, None)
        rows = [row for row in r if row]
    if not header or not rows:
        return None
    arr = np.array([[float(x) if x not in ("", "nan") else np.nan for x in row] for row in rows], dtype=float)
    return header, arr


def find_stream_csv(d: Path, meta: dict, key: str) -> Path | None:
    for s in meta.get("streams") or []:
        if s.get("key") == key:
            p = d / f"{s.get('stream')}.csv"
            if p.exists():
                return p
    return None


def hr_in_window(ts, x, fs, a, b):
    from scipy.signal import butter, filtfilt, find_peaks
    m = (ts >= a) & (ts < b)
    sig = x[m]
    sig = sig[~np.isnan(sig)]
    if len(sig) < fs * 8:
        return np.nan
    bb, aa = butter(2, [5, min(25, fs / 2 * 0.9)], btype="band", fs=fs)
    y = np.abs(filtfilt(bb, aa, sig))
    pk, _ = find_peaks(y, distance=int(0.3 * fs), height=0.4 * np.percentile(y, 98))
    ibi = np.diff(pk) / fs
    ok = ibi[(ibi >= 0.33) & (ibi <= 1.5)]
    if len(ok) < 8 or len(ibi) - len(ok) > 0.3 * len(ibi):
        return np.nan
    return 60.0 / np.median(ok)


# ------------------------------------------------------------------------------------------- windows
def session_windows(sess: dict, ep_rows: list[dict]) -> list[dict]:
    d, meta, markers = sess["dir"], sess["meta"], sess["markers"]
    pid = meta.get("participant_id")
    scfg = sensors_config()
    width = float((scfg.get("screen") or {}).get("width_px", 1920))
    frac = float((scfg.get("screen") or {}).get("editor_fraction", 0.55))
    gcfg = (scfg.get("streams") or {}).get("gaze") or {}
    ecfg = (scfg.get("streams") or {}).get("ecg") or {}

    inter = sess["interaction"]
    kd_t = np.array([e["lsl_timestamp"] for e in inter if e.get("event") == "keydown"])
    del_t = np.array([e["lsl_timestamp"] for e in inter if e.get("event") == "keydown" and e.get("category") == "delete"])
    run_t = np.array([e["lsl_timestamp"] for e in inter if e.get("event") == "run"])
    paste_t = np.array([e["lsl_timestamp"] for e in inter if e.get("event") == "paste"])
    mm = [(e["lsl_timestamp"], e.get("x"), e.get("y")) for e in inter if e.get("event") == "mouse_move"]
    mm = np.array([(t, float(x), float(y)) for t, x, y in mm if x is not None and y is not None]) if mm else np.zeros((0, 3))
    rew_t, prev = [], None
    for e in sess["transcript"]:
        if e.get("role") != "user":
            continue
        cur = (e.get("content") or "").lower().strip()
        if prev is not None and difflib.SequenceMatcher(None, prev, cur).ratio() > 0.6:
            rew_t.append(e.get("lsl_timestamp") or 0)
        prev = cur
    rew_t = np.array(rew_t)

    gaze = None
    gp = find_stream_csv(d, meta, "gaze")
    if gp:
        g = read_csv_cols(gp)
        if g:
            header, arr = g
            labels = header[1:]
            xc = gcfg.get("x_channel", 0)
            xi = labels.index(xc) if isinstance(xc, str) and xc in labels else (int(xc) if str(xc).isdigit() else 0)
            vc = gcfg.get("valid_channel", "")
            vi = labels.index(vc) if vc and vc in labels else None
            x = arr[:, 1 + xi]
            if str(gcfg.get("coords", "pixels")).startswith("norm"):
                x = x * width
            valid = ~np.isnan(x)
            if vi is not None:
                valid &= arr[:, 1 + vi] >= 0.5
            gaze = (arr[valid, 0], (x[valid] >= width * frac).astype(int))
    ecg = None
    ep_ = find_stream_csv(d, meta, "ecg")
    if ep_:
        e = read_csv_cols(ep_)
        if e:
            header, arr = e
            ch = int(ecfg.get("ecg_channel", 0)) if str(ecfg.get("ecg_channel", 0)).isdigit() else 0
            fs = float(ecfg.get("rate_hz", 250))
            ecg = (arr[:, 0], arr[:, 1 + ch], fs, str(ecfg.get("mode", "raw")))

    def count(arr, a, b):
        return int(np.sum((arr >= a) & (arr < b))) if len(arr) else 0

    # episode intervals and check-in intervals (absolute lsl times)
    probes, open_t = [], None
    for m in markers:
        if m["event"] == "probe_open":
            open_t = m["lsl_timestamp"]
        elif m["event"] == "probe_answer" and open_t is not None:
            probes.append((open_t, m["lsl_timestamp"]))
            open_t = None
    out = []
    for ph in task_phases(markers):
        t0 = ph["start"]
        eps = [r for r in ep_rows if r["participant"] == pid and r["task"] == ph["task"]]
        intervals = []
        for r in eps:
            on = t0 + float(r["onset_t"])
            res = r["resolution_t"] or None
            end_pos = t0 + float(res) if res else (on + float(r["stuck_s"]) if r["stuck_s"] else ph["end"])
            intervals.append((on, end_pos, r))
        a = ph["start"]
        while a + WIN <= ph["end"]:
            b = a + WIN
            if any(pa < b and pb > a for pa, pb in probes):
                a += STEP
                continue
            label = None
            for on, end_pos, _ in intervals:
                if a >= on and b <= end_pos:
                    label = 1
            if label is None:
                inside_any = any(a < end_pos + CALM_AFTER and b > on for on, end_pos, _ in intervals)
                if not inside_any:
                    label = 0
            if label is not None:
                kd = kd_t[(kd_t >= a) & (kd_t < b)] if len(kd_t) else kd_t
                gaps = np.diff(np.sort(kd)) if len(kd) > 1 else np.array([])
                mw = mm[(mm[:, 0] >= a) & (mm[:, 0] < b)] if len(mm) else mm
                speed = float(np.sum(np.hypot(np.diff(mw[:, 1]), np.diff(mw[:, 2])))) / WIN if len(mw) > 1 else 0.0
                f = {
                    "participant": pid, "task": ph["task"], "t_start": a - t0, "t_end": b - t0, "abs_end": b, "label": label,
                    "deletions": count(del_t, a, b), "rewrites": count(rew_t, a, b), "runs": count(run_t, a, b),
                    "pastes": count(paste_t, a, b), "pauses": int(np.sum(gaps > 2.0)), "mouse_speed": speed,
                    "gaze_switches": np.nan, "gaze_chat_share": np.nan, "hr_mean": np.nan,
                }
                if gaze is not None:
                    gm = (gaze[0] >= a) & (gaze[0] < b)
                    s = gaze[1][gm]
                    if len(s) > 1:
                        f["gaze_switches"] = float(np.sum(s[1:] != s[:-1]))
                        f["gaze_chat_share"] = float(np.mean(s))
                if ecg is not None:
                    ts, x, fs, mode = ecg
                    if mode == "hr":
                        m_ = (ts >= a) & (ts < b) & (x >= 30) & (x <= 220)
                        f["hr_mean"] = float(np.mean(x[m_])) if np.any(m_) else np.nan
                    else:
                        f["hr_mean"] = hr_in_window(ts, x, fs, a, b)
                out.append(f)
            a += STEP
    return out


def zscore_within(rows: list[dict]) -> None:
    feats = [f for r in RUNGS.values() for f in r if f != "hr_z_calm"]
    by_p: dict[str, list[dict]] = {}
    for r in rows:
        by_p.setdefault(r["participant"], []).append(r)
    for pr in by_p.values():
        calm_hr = np.array([r["hr_mean"] for r in pr if r["label"] == 0 and not np.isnan(r["hr_mean"])])
        mu_c, sd_c = (calm_hr.mean(), max(calm_hr.std(), 1.0)) if len(calm_hr) > 2 else (np.nan, np.nan)
        for r in pr:
            r["hr_z_calm"] = (r["hr_mean"] - mu_c) / sd_c if not np.isnan(mu_c) else np.nan
        for f in feats:
            v = np.array([r[f] for r in pr], dtype=float)
            mu, sd = np.nanmean(v) if np.any(~np.isnan(v)) else 0.0, np.nanstd(v) if np.any(~np.isnan(v)) else 1.0
            sd = sd if sd > 1e-9 else 1.0
            for r in pr:
                r[f] = 0.0 if np.isnan(r[f]) else (r[f] - mu) / sd
        for r in pr:
            if np.isnan(r["hr_z_calm"]):
                r["hr_z_calm"] = 0.0


# ------------------------------------------------------------------------------------------- models
def lopo_predict(X, y, groups, model_name):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    p = np.full(len(y), np.nan)
    for g in np.unique(groups):
        tr, te = groups != g, groups == g
        if len(np.unique(y[tr])) < 2:
            continue
        if model_name == "logreg":
            m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced"))
        else:
            m = RandomForestClassifier(n_estimators=300, min_samples_leaf=3, class_weight="balanced", random_state=0)
        m.fit(X[tr], y[tr])
        p[te] = m.predict_proba(X[te])[:, 1]
    return p


def auc_ci(y, p, boot, rng):
    from sklearn.metrics import roc_auc_score
    ok = ~np.isnan(p)
    y, p = y[ok], p[ok]
    if len(np.unique(y)) < 2:
        return np.nan, np.nan, np.nan
    auc = roc_auc_score(y, p)
    bs = []
    for _ in range(boot):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) < 2:
            continue
        bs.append(roc_auc_score(y[i], p[i]))
    lo, hi = (np.percentile(bs, 2.5), np.percentile(bs, 97.5)) if bs else (np.nan, np.nan)
    return auc, lo, hi


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", default=str(ROOT / "analysis" / "episodes.csv"))
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--include-unfinished", action="store_true")
    args = ap.parse_args()
    ep_path = Path(args.episodes)
    if not ep_path.exists():
        print("Run analysis/build_episode_table.py first.")
        return 1
    ep_rows = list(csv.DictReader(open(ep_path, encoding="utf-8")))
    rows = []
    for d in session_dirs(finished_only=not args.include_unfinished):
        sess = load_session(d)
        if sess:
            rows.extend(session_windows(sess, ep_rows))
    if not rows:
        print("No windows.")
        return 1
    zscore_within(rows)
    y = np.array([r["label"] for r in rows])
    groups = np.array([r["participant"] for r in rows])
    print(f"{len(rows)} windows, {int(y.sum())} positive, {len(np.unique(groups))} participants")
    if len(np.unique(groups)) < 2 or len(np.unique(y)) < 2:
        print("Need at least two participants and both classes for leave-one-participant-out.")
        return 1
    rng = np.random.default_rng(0)
    majority = max(y.mean(), 1 - y.mean())
    print(f"majority-class baseline: accuracy {majority:.3f}, AUC 0.500")
    results = []
    best = None
    for rung_set in ([1], [1, 2], [1, 2, 3]):
        cols = [f for r in rung_set for f in RUNGS[r]]
        X = np.array([[r[c] for c in cols] for r in rows], dtype=float)
        for name in ("logreg", "forest"):
            p = lopo_predict(X, y, groups, name)
            auc, lo, hi = auc_ci(y, p, args.boot, rng)
            label = "+".join(map(str, rung_set))
            results.append((label, name, auc, lo, hi))
            print(f"rungs {label:<6} {name:<7} AUC {auc:.3f}  95% CI [{lo:.3f}, {hi:.3f}]")
            if not np.isnan(auc) and (best is None or auc > best[0]):
                best = (auc, label, name, p)
    out = ROOT / "analysis" / "detector_results.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["rungs", "model", "auc", "ci_low", "ci_high", "majority_accuracy"])
        for r in results:
            w.writerow(list(r) + [round(majority, 4)])
    print("saved", out)
    if best is None:
        return 0

    # replay: threshold = Youden's J on the pooled out-of-fold predictions of the best model
    from sklearn.metrics import roc_curve
    auc, label, name, p = best
    ok = ~np.isnan(p)
    fpr, tpr, thr = roc_curve(y[ok], p[ok])
    th = float(thr[np.argmax(tpr - fpr)])
    print(f"best: rungs {label} {name} (AUC {auc:.3f}); replay threshold {th:.3f}")
    fieldnames = list(ep_rows[0].keys())
    for c in ("model_detect_t", "sensor_rule_t"):
        if c not in fieldnames:
            fieldnames.append(c)
    for er in ep_rows:
        on = float(er["onset_t"])
        end = float(er["resolution_t"]) if er.get("resolution_t") else on + float(er["stuck_s"] or 0)
        cand = [r["t_end"] for r, pr in zip(rows, p) if r["participant"] == er["participant"] and r["task"] == er["task"]
                and not np.isnan(pr) and pr >= th and on < r["t_end"] <= end + 1e-6]
        er["model_detect_t"] = round(min(cand), 3) if cand else ""
        er["sensor_rule_t"] = ""
    # live sensor rule's first time inside each episode, from features.csv
    for d in session_dirs(finished_only=not args.include_unfinished):
        sess = load_session(d)
        fp = d / "features.csv"
        if not sess or not fp.exists():
            continue
        phases = task_phases(sess["markers"])
        feat = list(csv.DictReader(open(fp, encoding="utf-8")))
        for er in ep_rows:
            if er.get("session_dir") != d.name:
                continue
            ph = next((q for q in phases if q["task"] == er["task"]), None)
            if not ph:
                continue
            on = ph["start"] + float(er["onset_t"])
            end = ph["start"] + (float(er["resolution_t"]) if er.get("resolution_t") else float(er["onset_t"]) + float(er["stuck_s"] or 0))
            hit = next((float(fr["lsl_timestamp"]) for fr in feat if fr.get("rule") == "1" and on <= float(fr["lsl_timestamp"]) <= end), None)
            er["sensor_rule_t"] = round(hit - ph["start"], 3) if hit is not None else ""
    with open(ep_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(ep_rows)
    print("replay columns written to", ep_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
