"""B2: extra behaviour + gaze features per 2-s window (GripSense-LLM).

Usage:  python extra_features.py --data data --out out

For every row of every data/<SESSION>/merged_windows.csv (same lsl_t, rounded to 3 decimals) this computes
keystroke, mouse, task and gaze features. "Trailing 20 s" = events with timestamp in [lsl_t + 2 - 20, lsl_t + 2).
Output: out/features_extra.csv  (participant, lsl_t, t_session_s, features; NaN when not computable).

Choices made after inspecting the logs (documented here so they can be checked):
- Deletion keys: keydown category == "delete" (the logger has no separate backspace category).
- Key source values are "chat", "editor", "other". k_chat_frac = share of keydowns with source == "chat".
- Hold time: each keydown is paired FIFO with the next unused keyup of the same (category, source) within 1 s.
- Flight time: gap between consecutive keydowns (any key), kept if < 2 s; assigned to the later keydown.
- Mouse speed / jerk: from consecutive mouse_move (x, y) samples; steps with dt <= 0 or dt > 0.5 s are skipped.
  speed = distance / dt; jerk = |d(acceleration)/dt| from the speed series (px/s^3).
- idle_s: window end minus the last keydown/keyup/mouse_move/click/wheel/scroll before the window end.
- runs_20s / apply_20s: "run" and "apply_click" markers.
- tests_passed: passing tests in the latest test_result of the window's task (task windows only, else NaN).
- since_test_gain_s: seconds since the passing count last went up within the current task. The count starts at 0 at
  the task's phase_start; if it has not gone up yet, the time since the task started is used.
- Blinks: runs where both pupil_l_mm and pupil_r_mm are missing, lasting 80-500 ms (from the first missing sample to
  the next sample with a pupil); counted by start time; per minute over 20 s. NaN if < 300 gaze rows in the 20 s.
- Fixations: dispersion-threshold (I-DT), (max x - min x) + (max y - min y) <= 35 px, min 100 ms, on rows with valid
  x/y; a time gap > 100 ms between rows ends a fixation. Raw x/y jitter is about 30 px sample to sample, so x and y
  are first smoothed with a 5-sample (~83 ms) centred rolling median inside each gap-free segment. Assigned by start time. Saccade amplitude = distance between
  centroids of consecutive fixations (gap between them <= 0.5 s), assigned to the later fixation.
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

TRAIL = 20.0
WIN = 2.0

FEATURES = ["k_hold_ms_med", "k_flight_ms_med", "k_del_frac", "k_del_bursts", "k_chat_frac",
            "rage_clicks", "m_speed_med", "m_jerk_med", "idle_s",
            "runs_20s", "apply_20s", "tests_passed", "since_test_gain_s",
            "blink_per_min", "fix_dur_med_ms", "sacc_amp_med_px"]


def load_events(path):
    df = pd.read_csv(path)
    rows = []
    for ts, js in zip(df["lsl_timestamp"].values, df["json"].values):
        try:
            d = json.loads(js)
        except Exception:
            continue
        d["_t"] = float(ts)
        rows.append(d)
    ev = pd.DataFrame(rows)
    if len(ev):
        ev = ev.sort_values("_t", kind="stable").reset_index(drop=True)
    return ev


def rng(t, lo, hi):
    """index slice of sorted array t with lo <= t < hi"""
    return np.searchsorted(t, lo, "left"), np.searchsorted(t, hi, "left")


def med(a):
    return float(np.median(a)) if len(a) else np.nan


# ---------------------------------------------------------------- keystrokes
def key_tables(I):
    kd = I[I.event == "keydown"][["_t", "category", "source"]].reset_index(drop=True)
    ku = I[I.event == "keyup"][["_t", "category", "source"]].reset_index(drop=True)
    # hold times, FIFO pairing per (category, source)
    hold_t, hold_v = [], []
    for key, g in kd.groupby(["category", "source"], dropna=False):
        ups = ku[(ku.category == key[0]) & (ku.source == key[1])]["_t"].values if len(ku) else np.array([])
        downs = g["_t"].values
        j = 0
        for d in downs:
            while j < len(ups) and ups[j] <= d:
                j += 1
            if j < len(ups) and ups[j] - d <= 1.0:
                hold_t.append(d)
                hold_v.append((ups[j] - d) * 1000.0)
                j += 1
    o = np.argsort(hold_t)
    hold_t = np.asarray(hold_t)[o] if len(hold_t) else np.array([])
    hold_v = np.asarray(hold_v)[o] if len(hold_v) else np.array([])
    kt = kd["_t"].values
    flight = np.diff(kt)
    ok = flight < 2.0
    fl_t, fl_v = kt[1:][ok], flight[ok] * 1000.0
    is_del = (kd["category"] == "delete").values
    is_chat = (kd["source"] == "chat").values
    return dict(kt=kt, is_del=is_del, is_chat=is_chat, hold_t=hold_t, hold_v=hold_v, fl_t=fl_t, fl_v=fl_v)


def del_bursts(flags):
    n, run = 0, 0
    for f in flags:
        if f:
            run += 1
            if run == 3:
                n += 1
        else:
            run = 0
    return n


# ---------------------------------------------------------------- mouse
def mouse_tables(I):
    mm = I[I.event == "mouse_move"][["_t", "x", "y"]].dropna().reset_index(drop=True)
    t, x, y = mm["_t"].values, mm["x"].values.astype(float), mm["y"].values.astype(float)
    if len(t) < 2:
        return dict(sp_t=np.array([]), sp_v=np.array([]), jk_t=np.array([]), jk_v=np.array([]))
    dt = np.diff(t)
    dist = np.hypot(np.diff(x), np.diff(y))
    ok = (dt > 0) & (dt <= 0.5)
    sp = np.where(ok, dist / np.where(dt > 0, dt, 1), np.nan)
    sp_t = t[1:]
    # jerk from consecutive valid speed samples
    acc = np.diff(sp) / np.where(np.diff(sp_t) > 0, np.diff(sp_t), np.nan)
    acc_ok = ok[1:] & ok[:-1] & (np.diff(sp_t) <= 0.5)
    acc = np.where(acc_ok, acc, np.nan)
    acc_t = sp_t[1:]
    jk = np.abs(np.diff(acc) / np.where(np.diff(acc_t) > 0, np.diff(acc_t), np.nan))
    jk_ok = acc_ok[1:] & acc_ok[:-1]
    jk = np.where(jk_ok, jk, np.nan)
    jk_t = acc_t[1:]
    m1, m2 = ~np.isnan(sp), ~np.isnan(jk)
    return dict(sp_t=sp_t[m1], sp_v=sp[m1], jk_t=jk_t[m2], jk_v=jk[m2])


# ---------------------------------------------------------------- gaze
def blinks(g):
    t = g["lsl_timestamp"].values
    miss = (g["pupil_l_mm"].isna() & g["pupil_r_mm"].isna()).values
    out = []
    i, n = 0, len(t)
    while i < n:
        if miss[i]:
            j = i
            while j < n and miss[j]:
                j += 1
            if j < n:  # need a valid sample after the gap
                dur = t[j] - t[i]
                if 0.080 <= dur <= 0.500:
                    out.append(t[i])
            i = j
        else:
            i += 1
    return np.asarray(out)


def fixations(g, disp=35.0, min_dur=0.100, max_gap=0.100):
    ok = g["x_px"].notna() & g["y_px"].notna() & (g["valid"] > 0)
    gg = g[ok]
    t = gg["lsl_timestamp"].values
    x = gg["x_px"].values.astype(float)
    y = gg["y_px"].values.astype(float)
    n = len(t)
    fx = []  # (start, end, cx, cy)
    if n == 0:
        return fx
    # segment on time gaps
    breaks = np.where(np.diff(t) > max_gap)[0] + 1
    starts = np.concatenate([[0], breaks])
    ends = np.concatenate([breaks, [n]])
    # 5-sample centred rolling median within each segment (raw GP3 x/y jitter is ~30 px sample to sample)
    seg_id = np.repeat(np.arange(len(starts)), ends - starts)
    sm = pd.DataFrame({"x": x, "y": y, "s": seg_id})
    x = sm.groupby("s")["x"].transform(lambda v: v.rolling(5, center=True, min_periods=1).median()).values
    y = sm.groupby("s")["y"].transform(lambda v: v.rolling(5, center=True, min_periods=1).median()).values
    tl, xl, yl = t.tolist(), x.tolist(), y.tolist()
    for s0, e0 in zip(starts, ends):
        i = s0
        while i < e0:
            # smallest window covering min_dur
            j = i
            while j < e0 and tl[j] - tl[i] < min_dur:
                j += 1
            if j >= e0:
                break
            xs, ys = xl[i:j + 1], yl[i:j + 1]
            mnx, mxx, mny, mxy = min(xs), max(xs), min(ys), max(ys)
            if (mxx - mnx) + (mxy - mny) <= disp:
                while j + 1 < e0:
                    nx, ny = xl[j + 1], yl[j + 1]
                    a, b, c, d = min(mnx, nx), max(mxx, nx), min(mny, ny), max(mxy, ny)
                    if (b - a) + (d - c) > disp:
                        break
                    mnx, mxx, mny, mxy = a, b, c, d
                    j += 1
                fx.append((tl[i], tl[j], float(np.mean(xl[i:j + 1])), float(np.mean(yl[i:j + 1]))))
                i = j + 1
            else:
                i += 1
    return fx


# ---------------------------------------------------------------- task
def task_tables(M):
    phases = []  # (task, start, end)
    cur = None
    for _, r in M.iterrows():
        if r.event == "phase_start" and r.get("kind") == "task":
            cur = [r.get("task"), r["_t"], np.inf]
            phases.append(cur)
        elif r.event == "phase_end" and r.get("kind") == "task" and cur is not None:
            cur[2] = r["_t"]
            cur = None
    tr = M[M.event == "test_result"]
    tests = []  # (t, task, n_pass)
    for _, r in tr.iterrows():
        res = r["results"] if isinstance(r["results"], dict) else {}
        tests.append((r["_t"], r.get("task"), int(sum(bool(v) for v in res.values()))))
    return phases, tests


def session_features(sdir):
    W = pd.read_csv(os.path.join(sdir, "merged_windows.csv"))
    I = load_events(os.path.join(sdir, "GripSense-Interaction.csv"))
    M = load_events(os.path.join(sdir, "GripSense-Markers.csv"))
    gpath = os.path.join(sdir, "gaze_aligned.csv")
    G = pd.read_csv(gpath) if os.path.exists(gpath) else pd.DataFrame(
        columns=["lsl_timestamp", "x_px", "y_px", "pupil_l_mm", "pupil_r_mm", "valid"])
    G = G.sort_values("lsl_timestamp").reset_index(drop=True)

    K = key_tables(I)
    Mo = mouse_tables(I)
    clk = I[I.event == "click"]["_t"].values
    rage_t = clk[2:][(clk[2:] - clk[:-2]) <= 1.0] if len(clk) >= 3 else np.array([])
    act_t = I[I.event.isin(["keydown", "keyup", "mouse_move", "click", "wheel", "scroll"])]["_t"].values
    run_t = M[M.event == "run"]["_t"].values
    app_t = M[M.event == "apply_click"]["_t"].values
    phases, tests = task_tables(M)
    gt = G["lsl_timestamp"].values
    bl_t = blinks(G)
    fx = fixations(G)
    fx_t = np.array([f[0] for f in fx])
    fx_d = np.array([(f[1] - f[0]) * 1000.0 for f in fx])
    sa_t, sa_v = [], []
    for a, b in zip(fx[:-1], fx[1:]):
        if b[0] - a[1] <= 0.5:
            sa_t.append(b[0])
            sa_v.append(float(np.hypot(b[2] - a[2], b[3] - a[3])))
    sa_t, sa_v = np.asarray(sa_t), np.asarray(sa_v)

    # per task: test history with gains, starting at 0 at phase start
    task_hist = []
    for task, ps, pe in phases:
        hist = [(t, n) for (t, tk, n) in tests if tk == task and ps <= t < pe]
        gains, best_prev = [ps], 0
        prev = 0
        for t, n in hist:
            if n > prev:
                gains.append(t)
            prev = n
        task_hist.append((task, ps, pe, np.array([h[0] for h in hist]), np.array([h[1] for h in hist]),
                          np.array(gains)))

    out = []
    for lsl_t, tsess, phase, task in zip(W["lsl_t"].values, W["t_session_s"].values, W["phase"].values, W["task"].values):
        hi = lsl_t + WIN
        lo = hi - TRAIL
        f = {}
        a, b = rng(K["hold_t"], lo, hi); f["k_hold_ms_med"] = med(K["hold_v"][a:b])
        a, b = rng(K["fl_t"], lo, hi); f["k_flight_ms_med"] = med(K["fl_v"][a:b])
        a, b = rng(K["kt"], lo, hi)
        nk = b - a
        f["k_del_frac"] = float(K["is_del"][a:b].mean()) if nk else np.nan
        f["k_del_bursts"] = del_bursts(K["is_del"][a:b])
        f["k_chat_frac"] = float(K["is_chat"][a:b].mean()) if nk else np.nan
        a, b = rng(rage_t, lo, hi); f["rage_clicks"] = int(b - a)
        a, b = rng(Mo["sp_t"], lo, hi); f["m_speed_med"] = med(Mo["sp_v"][a:b])
        a, b = rng(Mo["jk_t"], lo, hi); f["m_jerk_med"] = med(Mo["jk_v"][a:b])
        k = np.searchsorted(act_t, hi, "left")
        f["idle_s"] = float(hi - act_t[k - 1]) if k > 0 else np.nan
        a, b = rng(run_t, lo, hi); f["runs_20s"] = int(b - a)
        a, b = rng(app_t, lo, hi); f["apply_20s"] = int(b - a)
        f["tests_passed"] = np.nan
        f["since_test_gain_s"] = np.nan
        if phase == "task" and isinstance(task, str):
            for tk, ps, pe, ht, hn, gains in task_hist:
                if tk == task and ps <= hi and lsl_t < pe:
                    j = np.searchsorted(ht, hi, "left")
                    f["tests_passed"] = int(hn[j - 1]) if j > 0 else 0
                    g = np.searchsorted(gains, hi, "left")
                    f["since_test_gain_s"] = float(hi - gains[g - 1]) if g > 0 else np.nan
                    break
        a, b = rng(gt, lo, hi)
        if b - a >= 300:
            c, d = rng(bl_t, lo, hi); f["blink_per_min"] = (d - c) / TRAIL * 60.0
        else:
            f["blink_per_min"] = np.nan
        a, b = rng(fx_t, lo, hi); f["fix_dur_med_ms"] = med(fx_d[a:b])
        a, b = rng(sa_t, lo, hi); f["sacc_amp_med_px"] = med(sa_v[a:b])
        f["lsl_t"] = round(float(lsl_t), 3)
        f["t_session_s"] = tsess
        out.append(f)
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="out")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    sessions = sorted(d for d in os.listdir(args.data)
                      if os.path.isdir(os.path.join(args.data, d)) and d[:1] == "P")
    parts = []
    for s in sessions:
        pid = s.split("_")[0]
        df = session_features(os.path.join(args.data, s))
        df.insert(0, "participant", pid)
        parts.append(df)
        print(f"{pid}: {len(df)} windows", file=sys.stderr)
    F = pd.concat(parts, ignore_index=True)[["participant", "lsl_t", "t_session_s"] + FEATURES]
    F.to_csv(os.path.join(args.out, "features_extra.csv"), index=False)
    print(f"wrote {len(F)} rows to {os.path.join(args.out, 'features_extra.csv')}", file=sys.stderr)


if __name__ == "__main__":
    main()
