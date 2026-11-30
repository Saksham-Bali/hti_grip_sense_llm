"""FIX2-A3: put PPG, gaze, typing, mouse and episode labels of one session on one clock, in one table.

    python analysis/merge_session.py --session data/sessions/<ID> [--ppg <ppg_folder>] [--gazepoint-yml <NNNN-user.yml.gz>]

No sync taps are needed:
- PPG (MAXREFDES280 app): samples are stamped `start time + n * period` on the laptop clock, but the band starts
  streaming a few seconds after Start, so the stamps are early by a few seconds. The file's own `stop time` minus its
  last sample gives that delay; arm motion vs keystrokes checks it (and any drift) per quarter of the session.
- Gaze: the Gazepoint bridge stamps samples on the LSL clock. Sessions recorded before FIX2-A1 may have squeezed
  timestamps (LSL dejitter); they are re-timed from Gazepoint's own TIME (gp_time column).
- Gazepoint Analysis (optional): TIMETICK / 1e9 is already on the LSL clock (same Windows clock).

Writes into the session folder (originals are never changed): ppg_aligned.csv, gaze_aligned.csv,
[gazepoint_analysis_aligned.csv], merged_windows.csv, sync_report.json, sync_check.png
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT  # noqa: E402

sys.path.insert(0, str(ROOT / "backend"))
from config import sensors_config  # noqa: E402

GRID_S = 2.0
PPG_FS_NOMINAL = 100.0


# ------------------------------------------------------------------------------------------------ loading
def load_lsl_json_csv(path: Path) -> list[dict]:
    """GripSense-Markers.csv / GripSense-Interaction.csv: columns lsl_timestamp,json."""
    out = []
    if not path.exists():
        return out
    with open(path, encoding="utf-8") as f:
        r = csv.reader(f)
        next(r, None)
        for row in r:
            if len(row) < 2:
                continue
            try:
                d = json.loads(row[1])
            except json.JSONDecodeError:
                continue
            d["_t"] = float(row[0])
            out.append(d)
    out.sort(key=lambda d: d["_t"])
    return out


def ppg_bounds(path: Path) -> tuple[float | None, float | None]:
    """(start, stop) in unix seconds from the PPG file's own header/footer lines."""
    start = stop = None
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith("start time,"):
                start = float(line.split(",")[1]) / 1000
            elif line.startswith("stop time,"):
                stop = float(line.split(",")[1]) / 1000
    return start, stop


def find_ppg(arg: Path, t0_unix: float, t1_unix: float) -> Path | None:
    if arg.is_file():
        return arg
    best, best_ov = None, 0.0
    for p in sorted(arg.glob("*.ppg.csv")):
        a, b = ppg_bounds(p)
        if a is None:
            continue
        b = b if b is not None else a + 6 * 3600
        ov = min(b, t1_unix) - max(a, t0_unix)
        if ov > best_ov:
            best, best_ov = p, ov
    return best


def load_ppg(path: Path) -> tuple[pd.DataFrame, float | None, float | None]:
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    hdr = next(i for i, l in enumerate(lines) if l.startswith("timestamp,sampleNum"))
    n = 0
    for l in lines[hdr + 1:]:
        try:
            float(l.split(",", 1)[0])
        except ValueError:
            break
        n += 1
    df = pd.read_csv(path, skiprows=hdr, nrows=n, usecols=range(9), encoding="utf-8", encoding_errors="replace")
    df.columns = ["ts_ms", "n", "tag1", "tag2", "pd1", "pd2", "ax", "ay", "az"]
    start, stop = ppg_bounds(path)
    return df, start, stop


# ------------------------------------------------------------------------------------------------ helpers
def movavg(x: np.ndarray, n: int) -> np.ndarray:
    return np.convolve(x, np.ones(n) / n, "same") if n > 1 else x


def best_lag(acc_t, acc_v, key_t, t_from, t_to, lags, fs=50.0) -> tuple[float, float]:
    """Lag L (s) that maximises corr(acc(t - L), keys(t)) over [t_from, t_to]; acc_t is PPG-stamped unix time."""
    grid = np.arange(t_from, t_to, 1 / fs)
    k = np.zeros(len(grid))
    sel = key_t[(key_t >= t_from) & (key_t < t_to)]
    np.add.at(k, ((sel - t_from) * fs).astype(int).clip(0, len(grid) - 1), 1)
    k = movavg(k, 10)
    if k.std() == 0:
        return float("nan"), float("nan")
    ks = (k - k.mean()) / k.std()
    best = (float("nan"), -1.0)
    for L in lags:
        a = np.interp(grid - L, acc_t, acc_v)
        if a.std() == 0:
            continue
        r = float(np.mean((a - a.mean()) / a.std() * ks))
        if r > best[1]:
            best = (float(L), r)
    return best


def episode_spans(markers: list[dict]) -> list[dict]:
    spans, open_ = [], {}
    for m in markers:
        ev, t = m.get("event"), m["_t"]
        key = (m.get("task"), m.get("episode"))
        if ev == "failure_onset":
            open_[key] = {"task": m.get("task"), "episode": m.get("episode"), "repair": m.get("repair"),
                          "start": t, "end": None, "turns": [], "trigger_t": None, "trigger_source": None,
                          "parked": []}
            spans.append(open_[key])
        elif key in open_:
            sp = open_[key]
            if ev == "failure_turn":
                sp["turns"].append((t, m.get("turn")))
            elif ev == "trigger_point":
                sp["trigger_t"], sp["trigger_source"] = t, m.get("source")
            elif ev == "episode_parked":
                sp["parked"].append([t, None])
            elif ev == "episode_resumed" and sp["parked"] and sp["parked"][-1][1] is None:
                sp["parked"][-1][1] = t
            elif ev in ("episode_closed", "episode_aborted"):
                sp["end"] = t
                del open_[key]
    end_t = markers[-1]["_t"] if markers else 0
    for sp in spans:
        sp["end"] = sp["end"] if sp["end"] is not None else end_t
        for p in sp["parked"]:
            if p[1] is None:
                p[1] = sp["end"]
    return spans


# ------------------------------------------------------------------------------------------------ main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--session", required=True, type=Path)
    ap.add_argument("--ppg", type=Path, default=None, help="PPG .ppg.csv file or the folder holding them")
    ap.add_argument("--gazepoint-yml", type=Path, default=None, help="Gazepoint Analysis NNNN-user.yml.gz (optional)")
    ap.add_argument("--no-plot", action="store_true")
    args = ap.parse_args()
    d = args.session if args.session.is_absolute() else (Path.cwd() / args.session)
    if not d.exists():
        d = ROOT / args.session
    report: dict = {"session": d.name}

    # ---- step 1: clock mapping
    markers = load_lsl_json_csv(d / "GripSense-Markers.csv")
    if not markers:
        print("No GripSense-Markers.csv in", d)
        return 1
    unix_minus_lsl = float(np.median([m["unix_time"] - m["_t"] for m in markers if "unix_time" in m]))
    s0 = next((m["_t"] for m in markers if m.get("event") == "session_start"), markers[0]["_t"])
    s1 = next((m["_t"] for m in markers if m.get("event") == "session_end"), markers[-1]["_t"])
    report.update(unix_minus_lsl=unix_minus_lsl, session_start_lsl=s0, session_end_lsl=s1,
                  session_len_s=round(s1 - s0, 1))
    inter = load_lsl_json_csv(d / "GripSense-Interaction.csv")
    key_lsl = np.array([e["_t"] for e in inter if e.get("event") == "keydown"])
    del_lsl = np.array([e["_t"] for e in inter if e.get("event") == "keydown" and e.get("category") == "delete"])
    clicks = np.array([e["_t"] for e in inter if e.get("event") == "click"])
    mm = [(e["_t"], e.get("x"), e.get("y")) for e in inter if e.get("event") == "mouse_move"]

    # ---- step 2: PPG
    ppg = None
    if args.ppg is not None:
        p = find_ppg(args.ppg, s0 + unix_minus_lsl, s1 + unix_minus_lsl)
        if p is None:
            print(f"No PPG file in {args.ppg} overlaps this session.")
        else:
            df, start_u, stop_u = load_ppg(p)
            ts = df.ts_ms.values / 1000.0
            fs = (len(ts) - 1) / (ts[-1] - ts[0])
            acc = np.sqrt(df.ax.values.astype(float) ** 2 + df.ay.values ** 2 + df.az.values ** 2)
            hp = movavg(np.abs(acc - movavg(acc, 11)), 10)
            offset_stop = (stop_u - ts[-1]) if stop_u else float("nan")
            r = {"file": str(p), "samples": int(len(ts)), "missing_samples": int((np.diff(df.n.values) != 1).sum()),
                 "stamp_rate_hz": round(fs, 4), "offset_stop_s": round(offset_stop, 3)}
            key_u = key_lsl + unix_minus_lsl
            quarters = []
            if len(key_u) > 20 and not math.isnan(offset_stop):
                lags = np.arange(offset_stop - 1.5, offset_stop + 0.5 + 1e-9, 0.02)
                a_u, b_u = s0 + unix_minus_lsl, s1 + unix_minus_lsl
                for q in range(4):
                    qa = a_u + q * (b_u - a_u) / 4
                    qb = a_u + (q + 1) * (b_u - a_u) / 4
                    L, rr = best_lag(ts, hp, key_u, qa, qb, lags)
                    quarters.append({"mid_s": round((qa + qb) / 2 - a_u, 1), "lag_s": round(L, 3), "r": round(rr, 3)})
            r["motion_quarters"] = quarters
            good = [q for q in quarters if q["r"] >= 0.25 and not math.isnan(q["lag_s"])]
            if len(good) >= 3:
                x = np.array([q["mid_s"] for q in good]) + s0 + unix_minus_lsl
                y = np.array([q["lag_s"] for q in good])
                b, a = np.polyfit(x - ts[0], y, 1)
                offset = a + b * (ts - ts[0])
                r.update(method="motion_fit", fit_a_s=round(float(a), 3), fit_b_s_per_1000s=round(float(b) * 1000, 3))
                r["fit_vs_stop_at_end_s"] = round(float(offset[-1] - offset_stop), 3)
                if abs(r["fit_vs_stop_at_end_s"]) > 0.5:
                    r["warning"] = "motion fit and stop-time offset disagree by more than 0.5 s; check the file"
            else:
                offset = np.full(len(ts), offset_stop)
                r["method"] = "stop_time"
            lsl = ts + offset - unix_minus_lsl
            ppg = pd.DataFrame({"lsl_timestamp": lsl, "pd1": df.pd1.values, "pd2": df.pd2.values,
                                "ax": df.ax.values, "ay": df.ay.values, "az": df.az.values})
            ppg.to_csv(d / "ppg_aligned.csv", index=False, float_format="%.6f")
            r["covers_session"] = bool(lsl[0] <= s0 and lsl[-1] >= s1)
            report["ppg"] = r
            ppg_fs = fs

    # ---- step 3: gaze
    gaze = None
    scr = sensors_config().get("screen") or {}
    W, H = float(scr.get("width_px", 1920)), float(scr.get("height_px", 1080))
    frac = float(scr.get("editor_fraction", 0.55))
    gfile = next((d / n for n in ("Gazepoint-Gaze.csv", "GripSense-Gaze.csv") if (d / n).exists()), None)
    if gfile is None:
        gfile = next(iter(sorted(d.glob("*Gaze*.csv"))), None)
    if gfile is not None:
        g = pd.read_csv(gfile)
        gr = {"file": gfile.name, "samples": int(len(g))}
        if "gp_time" in g.columns and g.gp_time.notna().sum() > 10:
            dl, dg = np.diff(g.lsl_timestamp.values), np.diff(g.gp_time.values)
            err = float(np.nanmax(np.abs(dl - dg))) if len(dl) else 0.0
            gr["max_step_mismatch_s"] = round(err, 3)
            if err > 0.05:
                first = g.lsl_timestamp.values < g.lsl_timestamp.values[0] + 60
                off = float(np.median((g.lsl_timestamp - g.gp_time).values[first]))
                new = g.gp_time.values + off
                gr.update(retimed=True, max_correction_s=round(float(np.max(np.abs(new - g.lsl_timestamp.values))), 2))
                g["lsl_timestamp"] = new
            else:
                gr["retimed"] = False
        x, y = g.x_px.values.astype(float), g.y_px.values.astype(float)
        valid = (g.valid.values >= 0.5) & ~np.isnan(x)
        g["on_screen"] = valid & (x >= 0) & (x <= W) & (y >= 0) & (y <= H)
        idx = np.searchsorted(key_lsl, g.lsl_timestamp.values) if len(key_lsl) else None
        if idx is not None:
            lo = key_lsl[np.clip(idx - 1, 0, len(key_lsl) - 1)]
            hi = key_lsl[np.clip(idx, 0, len(key_lsl) - 1)]
            dist = np.minimum(np.abs(g.lsl_timestamp.values - lo), np.abs(hi - g.lsl_timestamp.values))
            g["typing"] = dist < 1.0
        else:
            g["typing"] = False
        g.to_csv(d / "gaze_aligned.csv", index=False, float_format="%.6f")
        ins = (g.lsl_timestamp >= s0) & (g.lsl_timestamp <= s1)
        gi = g[ins]
        gr["valid_frac"] = round(float((gi.valid >= 0.5).mean()), 3) if len(gi) else None
        gr["onscreen_frac"] = round(float(gi.on_screen.mean()), 3) if len(gi) else None
        if len(gi) and gi.typing.any():
            gr["onscreen_frac_typing"] = round(float(gi.on_screen[gi.typing].mean()), 3)
            gr["onscreen_frac_not_typing"] = round(float(gi.on_screen[~gi.typing].mean()), 3)
        mins = ((gi.lsl_timestamp - s0) // 60).astype(int)
        gr["rate_per_minute_hz"] = [round(c / 60.0, 1) for c in mins.value_counts().sort_index().values]
        report["gaze"] = gr
        gaze = g

    # optional Gazepoint Analysis raw file
    if args.gazepoint_yml is not None and args.gazepoint_yml.exists():
        txt = gzip.open(args.gazepoint_yml, "rt", encoding="utf-8", errors="replace").read()
        txt = txt[txt.index("Data:"):]
        fields = ["TIME", "TIMETICK", "BPOGX", "BPOGY", "BPOGV", "LPMM", "LPMMV", "RPMM", "RPMMV"]
        pats = {k: re.compile(r"\b" + k + r":\s*([-\d.e+]+)") for k in fields}
        rows = []
        for rec in re.findall(r"\{ MID:(.*?)\}", txt, re.S):
            row = []
            for k in fields:
                m = pats[k].search(rec)
                row.append(float(m.group(1)) if m else np.nan)
            rows.append(row)
        ga = pd.DataFrame(rows, columns=fields)
        ga.insert(0, "lsl_timestamp", ga.TIMETICK / 1e9)
        ga.to_csv(d / "gazepoint_analysis_aligned.csv", index=False, float_format="%.6f")
        gar = {"file": str(args.gazepoint_yml), "samples": int(len(ga)),
               "first_lsl": float(ga.lsl_timestamp.iloc[0]), "last_lsl": float(ga.lsl_timestamp.iloc[-1])}
        if gaze is not None and "gp_time" in gaze.columns:
            A = np.round(np.c_[ga.LPMM, ga.RPMM], 2)
            G = np.round(np.c_[gaze.pupil_l_mm, gaze.pupil_r_mm], 2)
            look = {}
            for i in range(len(A) - 4):
                look.setdefault(tuple(A[i:i + 4].ravel()), []).append(i)
            dt, dl = [], []
            for j in range(0, len(G) - 4, 25):
                c = look.get(tuple(G[j:j + 4].ravel()))
                if c and len(c) == 1 and not np.isnan(G[j]).any():
                    dt.append(gaze.gp_time.values[j] - ga.TIME.values[c[0]])
                    dl.append(gaze.lsl_timestamp.values[j] - ga.lsl_timestamp.values[c[0]])
            if dt:
                gar.update(matched=len(dt), gp_time_minus_TIME_std_s=round(float(np.std(dt)), 5),
                           bridge_minus_analysis_median_s=round(float(np.median(dl)), 4),
                           bridge_minus_analysis_p95_abs_s=round(float(np.percentile(np.abs(dl), 95)), 4))
        report["gazepoint_analysis"] = gar

    # ---- step 4: heart rate
    t_grid = np.arange(s0, s1, GRID_S)
    hr = np.full(len(t_grid), np.nan)
    hr_ok = np.zeros(len(t_grid), bool)
    snr = np.full(len(t_grid), np.nan)
    motion = np.full(len(t_grid), np.nan)
    if ppg is not None:
        from scipy.signal import butter, filtfilt, welch
        fs = ppg_fs
        b, a = butter(2, [0.7 / (fs / 2), 3.0 / (fs / 2)], "band")
        x = filtfilt(b, a, -ppg.pd1.values.astype(float))
        accm = np.sqrt(ppg.ax.values.astype(float) ** 2 + ppg.ay.values ** 2 + ppg.az.values ** 2)
        mhp = np.abs(accm - movavg(accm, 11))
        pt = ppg.lsl_timestamp.values
        for i, t in enumerate(t_grid + GRID_S / 2):
            m = (pt >= t - 10) & (pt < t + 10)
            if m.sum() < fs * 15:
                continue
            f, P = welch(x[m], fs, nperseg=min(int(m.sum()), 2048))
            band = (f > 0.8) & (f < 2.5)
            k = int(np.argmax(P[band]))
            hr[i] = f[band][k] * 60
            snr[i] = P[band][k] / np.median(P[band])
            motion[i] = float(mhp[m].mean())
        mlim = np.nanpercentile(motion, 75) if np.isfinite(motion).any() else np.inf
        cand = (~np.isnan(hr)) & (snr >= 4) & (motion <= mlim)
        # anchor: the session's typical rate among clean candidates, so slow drift into an artefact (around 50 bpm on
        # 20 Nov, at the band edge) is rejected; a sitting adult's HR stays within +-20 bpm of it
        anchor = float(np.median(hr[cand])) if cand.any() else np.nan
        report.setdefault("ppg", {})["hr_anchor_bpm"] = round(anchor, 1) if not np.isnan(anchor) else None
        last = None
        for i in range(len(t_grid)):
            if not cand[i] or abs(hr[i] - anchor) > 20:
                continue
            if last is None or abs(hr[i] - last) <= 8:
                hr_ok[i] = True
                last = hr[i]
        report.setdefault("ppg", {})["hr_ok_frac"] = round(float(hr_ok.mean()), 3)
        report["ppg"]["hr_median_ok_bpm"] = round(float(np.nanmedian(hr[hr_ok])), 1) if hr_ok.any() else None

    # ---- step 5: window table
    phases = []
    cur = None
    for m in markers:
        if m.get("event") == "phase_start":
            cur = {"kind": m.get("kind"), "task": m.get("task"), "start": m["_t"], "end": s1}
            if phases:
                phases[-1]["end"] = min(phases[-1]["end"], m["_t"])
            phases.append(cur)
        elif m.get("event") == "phase_end" and cur is not None:
            cur["end"] = m["_t"]
    spans = episode_spans(markers)
    mm_t = np.array([t for t, _, _ in mm]) if mm else np.zeros(0)
    mm_xy = np.array([[x or 0, y or 0] for _, x, y in mm], float) if mm else np.zeros((0, 2))
    mm_step = np.r_[0, np.hypot(*np.diff(mm_xy, axis=0).T)] if len(mm_xy) > 1 else np.zeros(len(mm_xy))
    rows = []
    gt = gaze.lsl_timestamp.values if gaze is not None else None
    for i, t in enumerate(t_grid):
        te = t + GRID_S
        ph = next((p for p in reversed(phases) if p["start"] <= t < p["end"]), None)
        sp = next((s for s in spans if s["start"] <= t < s["end"]
                   and not any(a <= t < b for a, b in s["parked"])), None)
        row = {"lsl_t": round(t, 3), "t_session_s": round(t - s0, 1),
               "phase": ph["kind"] if ph else None, "task": ph["task"] if ph else None,
               "episode": sp["episode"] if sp else None,
               "episode_turn": max([tn for tt, tn in sp["turns"] if tt <= t], default=0) if sp else None,
               "repair": sp["repair"] if sp else None,
               "trigger_source": sp["trigger_source"] if sp else None,
               "triggered": (sp["trigger_t"] is not None and sp["trigger_t"] <= t) if sp else None,
               "since_onset_s": round(t - sp["start"], 1) if sp else None,
               "hr_bpm": round(hr[i], 1) if not np.isnan(hr[i]) else None, "hr_ok": bool(hr_ok[i]),
               "motion": round(motion[i], 1) if not np.isnan(motion[i]) else None}
        if gt is not None:
            a, b = np.searchsorted(gt, [t, te])
            w = gaze.iloc[a:b]
            n = len(w)
            row["gaze_rate_hz"] = round(n / GRID_S, 1)
            row["gaze_valid_frac"] = round(float((w.valid >= 0.5).mean()), 3) if n else None
            row["gaze_onscreen_frac"] = round(float(w.on_screen.mean()), 3) if n else None
            pw = w[w.on_screen & ~w.typing]
            pm = pw[["pupil_l_mm", "pupil_r_mm"]].mean(axis=1, skipna=False).dropna()
            pm = pm[(pm > 1.5) & (pm < 9)]
            row["pupil_mm"] = round(float(pm.mean()), 4) if len(pm) else None
            row["pupil_n"] = int(len(pm))
            ws = w[w.on_screen]
            sides = (ws.x_px.values >= W * frac).astype(int)
            row["code_chat_switches"] = int(np.sum(sides[1:] != sides[:-1])) if len(sides) > 1 else 0
        row["keys_per_s"] = round(int(((key_lsl >= t) & (key_lsl < te)).sum()) / GRID_S, 2)
        row["delete_per_s"] = round(int(((del_lsl >= t) & (del_lsl < te)).sum()) / GRID_S, 2)
        sel = (mm_t >= t) & (mm_t < te)
        row["mouse_px_per_s"] = round(float(mm_step[sel].sum()) / GRID_S, 1) if len(mm_t) else 0.0
        row["clicks"] = int(((clicks >= t) & (clicks < te)).sum())
        rows.append(row)
    pd.DataFrame(rows).to_csv(d / "merged_windows.csv", index=False)
    report["windows"] = len(rows)

    # ---- step 6: report + plot
    (d / "sync_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    if not args.no_plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(3, 1, figsize=(11, 8))
        pr = report.get("ppg") or {}
        if pr.get("motion_quarters"):
            q = pr["motion_quarters"]
            ax[0].plot([x["mid_s"] for x in q], [x["lag_s"] for x in q], "o-", label="arm motion vs typing")
            ax[0].axhline(pr.get("offset_stop_s", np.nan), color="grey", ls="--", label="stop-time offset")
            ax[0].legend(fontsize=8)
        ax[0].set_ylabel("PPG offset (s)")
        ax[0].set_title("PPG clock correction", fontsize=10)
        tt = t_grid - s0
        ax[1].plot(tt, hr, color="lightgrey", lw=0.8)
        ax[1].plot(tt[hr_ok], hr[hr_ok], ".", ms=3)
        for s in spans:
            ax[1].axvspan(s["start"] - s0, s["end"] - s0, color="orange" if s["repair"] else "steelblue", alpha=0.15)
        ax[1].set_ylabel("HR (bpm)")
        ax[1].set_title("Heart rate (dots = usable windows); orange = repair episode, blue = no repair", fontsize=10)
        if report.get("gaze"):
            rates = report["gaze"]["rate_per_minute_hz"]
            ax[2].bar(range(len(rates)), rates, color="steelblue")
            ax[2].axhline(55, color="red", ls="--", lw=0.8)
            ax[2].set_ylabel("gaze Hz")
            ax[2].set_xlabel("session minute")
            ax[2].set_title("Eye-tracker rate per minute (red line = 55 Hz)", fontsize=10)
        plt.tight_layout()
        plt.savefig(d / "sync_check.png", dpi=90)

    pr, gr = report.get("ppg") or {}, report.get("gaze") or {}
    print(f"session {d.name}: {report['session_len_s']:.0f} s, {len(rows)} windows -> merged_windows.csv")
    if pr:
        print(f"PPG: {Path(pr.get('file', '')).name}, {pr.get('samples')} samples, {pr.get('missing_samples')} missing; "
              f"offset from stop time {pr.get('offset_stop_s')} s; method {pr.get('method')}")
        if pr.get("motion_quarters"):
            print("PPG motion check per quarter: " + ", ".join(f"{q['lag_s']} s (r={q['r']})" for q in pr["motion_quarters"]))
        print(f"PPG heart rate usable in {100 * pr.get('hr_ok_frac', 0):.0f}% of windows"
              + (f" ({pr['warning']})" if pr.get("warning") else ""))
    if gr:
        print(f"Gaze: valid {gr.get('valid_frac')}, on screen {gr.get('onscreen_frac')}"
              + (f", re-timed (max correction {gr.get('max_correction_s')} s)" if gr.get("retimed") else "")
              + f"; minutes below 55 Hz: {sum(1 for r in gr.get('rate_per_minute_hz', [])[:-1] if r < 55)}")
    if report.get("gazepoint_analysis"):
        ga = report["gazepoint_analysis"]
        print(f"Gazepoint Analysis: {ga['samples']} samples; bridge minus Analysis median "
              f"{ga.get('bridge_minus_analysis_median_s')} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
