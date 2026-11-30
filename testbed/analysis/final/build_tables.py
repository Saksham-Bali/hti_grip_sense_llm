"""End-term analysis, step 1: build the analysis tables for all participants.

    python analysis/final/build_tables.py

Reads every data/sessions/P##_* folder that has merged_windows.csv (run analysis/merge_session.py first) and writes
analysis/final_out/:
  episodes_all.csv   one row per scripted failure (timing, trigger, repair, ratings, recovery, sensor summaries)
  windows_all.csv    one row per 2-s window with labels (failure / calm) and per-person robust z-scores
  qc_table.csv       data volume and quality per participant
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt

ROOT = Path(__file__).resolve().parents[2]
SESS = ROOT / "data" / "sessions"
OUT = ROOT / "analysis" / "final_out"
OLD_PROTOCOL = {"P01"}          # 24 Nov build: 14-min tasks, up to 4 wrong replies
PARTIAL = {"P10"}               # task 1 only
TEST_OF = {"F1": "test_1", "F3": "test_2", "F4": "test_3"}   # F2 (explanation loop) has no test
CALM_GAP_S = 30.0               # calm windows start this long after a failure closed
PHASE_SKIP_S = 10.0             # and this long after a phase started
BASE_FEATS = ["hr", "pulse_amp", "pupil_mm", "gaze_valid_frac", "gaze_onscreen_frac", "code_chat_switches",
              "keys_per_s", "delete_per_s", "mouse_px_per_s", "clicks", "motion"]


def sessions() -> dict[str, Path]:
    out = {}
    for d in sorted(SESS.glob("P[0-9][0-9]_*")):
        if (d / "merged_windows.csv").exists() and (d / "GripSense-Markers.csv").exists():
            out[d.name[:3]] = d          # a later folder with the same ID wins
    return out


def load_markers(d: Path) -> list[dict]:
    rows = []
    with open(d / "GripSense-Markers.csv", encoding="utf-8") as f:
        r = csv.reader(f)
        next(r, None)
        for row in r:
            try:
                j = json.loads(row[1])
            except (json.JSONDecodeError, IndexError):
                continue
            j["_t"] = float(row[0])
            rows.append(j)
    rows.sort(key=lambda x: x["_t"])
    return rows


def episodes_for(pid: str, mk: list[dict]) -> list[dict]:
    s0 = next((m["_t"] for m in mk if m.get("event") == "session_start"), mk[0]["_t"])
    eps, cur, task_order, tests = [], {}, [], []
    for m in mk:
        ev, t, task = m.get("event"), m["_t"], m.get("task")
        if ev == "phase_start" and m.get("kind") == "task" and task not in task_order:
            task_order.append(task)
        if ev == "failure_onset":
            ep = dict(participant=pid, task=task,
                      task_index=task_order.index(task) + 1 if task in task_order else np.nan,
                      episode=m.get("episode"), repair=bool(m.get("repair")), onset_t=t,
                      order_in_task=sum(1 for e in eps if e["task"] == task) + 1, turns={},
                      trig_t=None, trig_source=None, trig_turn=None, res_t=None, res_kind=None, close_t=None,
                      close_reason=None, frustration=np.nan, trust=np.nan, wrong_applies=0, correct_apply_t=None,
                      first_press_t=None, parked=0)
            eps.append(ep)
            cur[(task, ep["episode"])] = ep
            continue
        ep = cur.get((task, m.get("episode"))) if m.get("episode") else None
        if ev == "failure_render" and ep is not None:
            tn = m.get("turn")
            if tn is not None and tn not in ep["turns"]:
                ep["turns"][tn] = t
        elif ev == "trigger_point" and ep is not None and ep["trig_t"] is None:
            ep.update(trig_t=t, trig_source=m.get("source"), trig_turn=m.get("turn"))
        elif ev == "resolution_sent" and ep is not None and ep["res_t"] is None:
            ep.update(res_t=t, res_kind=m.get("kind"))
        elif ev in ("episode_closed", "episode_aborted") and ep is not None and ep["close_t"] is None:
            ep.update(close_t=t, close_reason="resolved" if ev == "episode_closed" else f"aborted_{m.get('reason')}")
        elif ev == "episode_parked" and ep is not None:
            ep["parked"] += 1
        elif ev == "probe_answer" and ep is not None:
            ep["frustration"], ep["trust"] = m.get("frustration", np.nan), m.get("trust", np.nan)
        elif ev == "apply_click":
            k = str(m.get("kind") or "")
            if k.startswith("failure_") and m.get("changed") and ep is not None:
                ep["wrong_applies"] += 1
            if (k.startswith("correct_help") or k.startswith("repair_help")) and m.get("changed"):
                e2 = cur.get((task, k.split("_")[-1]))
                if e2 is not None and e2["correct_apply_t"] is None:
                    e2["correct_apply_t"] = t
        elif ev == "force_trigger_pressed":
            for e in reversed(eps):
                if e["task"] == task and e["close_t"] is None and e["onset_t"] <= t:
                    if e["first_press_t"] is None:
                        e["first_press_t"] = t
                    break
        elif ev == "test_result":
            tests.append((t, task, m.get("results") or {}))
    for e in eps:
        test = TEST_OF.get(e["episode"])
        e["pass_t"] = None
        if test and e["res_t"] is not None:
            e["pass_t"] = next((t for t, task, r in tests if task == e["task"] and t >= e["res_t"] and r.get(test)), None)
        before = [tn for tn, tt in e["turns"].items() if e["res_t"] is None or tt < e["res_t"]]
        e["n_wrong"] = len(before)
        e["t2_t"] = e["turns"].get(2)
        e.pop("turns")
        for k in ("onset_t", "trig_t", "res_t", "close_t", "correct_apply_t", "first_press_t", "pass_t", "t2_t"):
            e[k.replace("_t", "_s") if k != "onset_t" else "onset_s"] = (e[k] - s0) if e[k] is not None else np.nan
        e["time_to_code_s"] = e["res_t"] - e["onset_t"] if e["res_t"] is not None else np.nan
        e["code_to_pass_s"] = e["pass_t"] - e["res_t"] if e["pass_t"] is not None else np.nan
        e["protocol"] = "old" if pid in OLD_PROTOCOL else "current"
    return eps


def pulse_amplitude(d: Path, t_grid: np.ndarray) -> np.ndarray:
    """Beat amplitude of the band-passed PPG in an 8-s context around each 2-s window (NaN without PPG)."""
    p = d / "ppg_aligned.csv"
    amp = np.full(len(t_grid), np.nan)
    if not p.exists():
        return amp
    ppg = pd.read_csv(p, usecols=["lsl_timestamp", "pd1"]).dropna()
    if len(ppg) < 2000:
        return amp
    ts = ppg.lsl_timestamp.values
    fs = 1.0 / np.median(np.diff(ts))
    b, a = butter(2, [0.7 / (fs / 2), 3.0 / (fs / 2)], "band")
    x = filtfilt(b, a, -ppg.pd1.values.astype(float))
    lo = np.searchsorted(ts, t_grid - 3.0)
    hi = np.searchsorted(ts, t_grid + 5.0)
    for i, (a_, b_) in enumerate(zip(lo, hi)):
        if b_ - a_ > fs * 6:
            seg = x[a_:b_]
            amp[i] = np.percentile(seg, 95) - np.percentile(seg, 5)
    return amp


def live_rule(d: Path, t_grid: np.ndarray) -> np.ndarray:
    p = d / "features.csv"
    fired = np.zeros(len(t_grid), float)
    if not p.exists():
        return np.full(len(t_grid), np.nan)
    f = pd.read_csv(p)
    if "rule" not in f.columns:
        return np.full(len(t_grid), np.nan)
    truthy = ~f["rule"].astype(str).str.strip().str.lower().isin(["", "0", "false", "none", "nan", "0.0"])
    tt = f.loc[truthy, "lsl_timestamp"].values
    if len(tt):
        idx = np.searchsorted(t_grid, tt, side="right") - 1
        idx = idx[(idx >= 0) & (idx < len(t_grid))]
        fired[idx] = 1.0
    return fired


def windows_for(pid: str, d: Path, eps: list[dict]) -> pd.DataFrame:
    w = pd.read_csv(d / "merged_windows.csv")
    w.insert(0, "participant", pid)
    t = w.lsl_t.values
    w["hr"] = np.where(w.hr_ok.astype(bool), w.hr_bpm, np.nan)
    w["pulse_amp"] = np.where(w.hr_ok.astype(bool), pulse_amplitude(d, t + 1.0), np.nan)
    w["rule_fired"] = live_rule(d, t)
    inside = np.zeros(len(w), bool)
    since_close = np.full(len(w), np.inf)
    res_of = {}
    for e in eps:
        end = e["close_t"] if e["close_t"] is not None else (e["res_t"] if e["res_t"] is not None else t.max() + 2)
        inside |= (t + 2 > e["onset_t"]) & (t < end)
        since_close = np.where(t >= end, np.minimum(since_close, t - end), since_close)
        res_of[(e["task"], e["episode"])] = e["res_t"] if e["res_t"] is not None else np.inf
    new_phase = w.phase.ne(w.phase.shift()).cumsum()
    phase_start = w.groupby(new_phase).lsl_t.transform("min").values
    res_t = np.array([res_of.get((tk, ep), np.inf) if isinstance(ep, str) else np.inf
                      for tk, ep in zip(w.task, w.episode)])
    w["failure"] = (w.episode.notna() & (w.episode_turn.fillna(0) >= 2) & (t < res_t)).astype(int)
    w["calm"] = ((w.phase == "task") & ~inside & (since_close >= CALM_GAP_S)
                 & (t - phase_start >= PHASE_SKIP_S)).astype(int)
    w["label"] = np.where(w.failure == 1, 1, np.where(w.calm == 1, 0, np.nan))
    # per-person robust z against rest + calm windows
    base = (w.phase == "rest") | (w.calm == 1)
    for f in BASE_FEATS:
        x = pd.to_numeric(w[f], errors="coerce")
        b = x[base].dropna()
        if len(b) < 10:
            w[f + "_z"] = np.nan
            continue
        med = b.median()
        mad = (b - med).abs().median() * 1.4826
        if not np.isfinite(mad) or mad < 1e-9:
            mad = b.std() if b.std() > 1e-9 else 1.0
        w[f + "_z"] = ((x - med) / mad).clip(-10, 10)
    zc = [f + "_z" for f in BASE_FEATS]
    roll = w[zc].rolling(10, min_periods=3)
    r20 = roll.mean()
    r20.columns = [c + "_r20" for c in zc]
    m5 = w[zc].rolling(5, min_periods=2).mean()
    slope = (m5 - m5.shift(5))
    slope.columns = [c + "_slope" for c in zc]
    return pd.concat([w, r20, slope], axis=1)


def qc_row(pid: str, d: Path, w: pd.DataFrame, eps: list[dict]) -> dict:
    chat = [json.loads(x) for x in open(d / "chat.jsonl", encoding="utf-8")] if (d / "chat.jsonl").exists() else []
    task = w[w.phase == "task"]
    trig = pd.Series([e["trig_source"] for e in eps if e["trig_source"]]).value_counts().to_dict()
    return dict(participant=pid, protocol="old" if pid in OLD_PROTOCOL else ("partial" if pid in PARTIAL else "current"),
                session_min=round(len(w) * 2 / 60, 1), task_min=round(len(task) * 2 / 60, 1),
                tasks=int(task.task.nunique()), failures=len(eps), repair_failures=sum(e["repair"] for e in eps),
                resolved=sum(e["res_t"] is not None for e in eps),
                rated=int(sum(np.isfinite(e["frustration"]) for e in eps if e["frustration"] is not None)),
                user_messages=sum(1 for c in chat if c.get("role") == "user"),
                hr_usable_pct=round(100 * w.hr_ok.astype(bool).mean(), 0),
                gaze_valid_pct=round(100 * w.gaze_valid_frac.mean(), 0),
                failure_windows=int(w.failure.sum()), calm_windows=int(w.calm.sum()),
                **{f"trig_{k}": v for k, v in trig.items()})


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    E, W, Q = [], [], []
    for pid, d in sessions().items():
        mk = load_markers(d)
        eps = episodes_for(pid, mk)
        w = windows_for(pid, d, eps)
        E += eps
        W.append(w)
        Q.append(qc_row(pid, d, w, eps))
        print(f"{pid}: {len(eps)} failures, {int(w.failure.sum())} failure / {int(w.calm.sum())} calm windows")
    E = pd.DataFrame(E)
    W = pd.concat(W, ignore_index=True)
    Q = pd.DataFrame(Q).fillna(0)
    E.drop(columns=[c for c in E.columns if c.endswith("_t") and c != "onset_t"], errors="ignore").to_csv(
        OUT / "episodes_all.csv", index=False)
    E.to_pickle(OUT / "episodes_all.pkl")
    W.to_csv(OUT / "windows_all.csv", index=False)
    Q.to_csv(OUT / "qc_table.csv", index=False)
    print(f"{len(Q)} participants, {len(E)} failures, {len(W)} windows -> {OUT}")


if __name__ == "__main__":
    main()
