"""B3 / RQ3: reliance on wrong AI fixes (GripSense-LLM). Uses GripSense-Markers.csv only.

Usage: python reliance.py --data data --out out
Writes out/reliance_episodes.csv (one row per failure episode), out/reliance_replies.csv (one row per wrong reply),
out/B3_stats.txt and out/B3_reliance.png.

Definitions (after inspecting the logs):
- Episode = failure_onset (task, episode). Wrong replies shown = failure_render count for that episode.
- A wrong reply's code was applied if an apply_click with kind "failure_<EP>" and changed == True belongs to it.
  apply_click carries message_index; each message_index is mapped to a wrong-reply number by the number of
  failure_render events of that episode at or before the first apply click with that message_index.
  F2 (explanation loop) has no code, so reliance shares use F1, F3, F4 only.
- Correct code shown = resolution_sent (repair_help_* in repair, correct_help_* in no-repair).
  Correct code applied = first apply_click of kind correct_help_<EP> / repair_help_<EP> / fix_repeat_<EP> in the same
  task (the episode field is None after closing, so matching uses kind + task).
- Runs after a wrong fix = run markers within 60 s after each applied wrong reply's first changing apply click.
- Linked test: F1 -> test_1, F3 -> test_2, F4 -> test_3. Time to pass = first test_result after the correct code was
  shown with that test True (same task). If the test already passed before the correct code was shown, the flag
  test_passed_before_correct is set and the time is left empty.
- Ratings = probe_answer with the same task + episode. Close reason = episode_closed (resolved), episode_aborted
  (its reason), or open_at_end.
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd
from scipy import stats

INK, SLATE, BLUE, LBLUE, ORANGE, GREY = "#1B2430", "#465061", "#2A5A8C", "#9DB4CF", "#A34F1C", "#8A93A3"
LINKED = {"F1": "test_1", "F3": "test_2", "F4": "test_3"}
CODE_EPS = ("F1", "F3", "F4")
PAIRED = [f"P{i:02d}" for i in range(2, 17)]


def load_markers(path):
    df = pd.read_csv(path)
    rows = []
    for ts, js in zip(df["lsl_timestamp"].values, df["json"].values):
        d = json.loads(js)
        d.pop("full_text", None)
        d["_t"] = float(ts)
        rows.append(d)
    return pd.DataFrame(rows).sort_values("_t", kind="stable").reset_index(drop=True)


def session_episodes(sdir, pid):
    M = load_markers(os.path.join(sdir, "GripSense-Markers.csv"))
    ev = M["event"]
    onsets = M[ev == "failure_onset"]
    eps, replies = [], []
    order = {}
    for _, o in onsets.iterrows():
        task, ep = o["task"], o["episode"]
        order[task] = order.get(task, 0) + 1
        sel = lambda name: M[(ev == name) & (M.get("task") == task) & (M.get("episode") == ep)]
        renders = sel("failure_render")["_t"].values
        n_wrong = len(renders)
        # wrong-fix applies
        ap = M[(ev == "apply_click") & (M["task"] == task) & (M["kind"] == f"failure_{ep}")]
        first_by_msg = ap.groupby("message_index")["_t"].min().to_dict()
        msg_reply = {m: int((renders <= t + 1e-6).sum()) for m, t in first_by_msg.items()}
        runs = M[(ev == "run") & (M["task"] == task)]["_t"].values
        applied_reply = {}
        for k in range(1, n_wrong + 1):
            applied_reply[k] = None
        for _, a in ap[ap["changed"] == True].iterrows():  # noqa: E712
            k = msg_reply.get(a["message_index"], 0)
            if k >= 1 and (k not in applied_reply or applied_reply[k] is None):
                applied_reply[k] = a["_t"]
        any_click_reply = {msg_reply.get(m, 0) for m in first_by_msg}
        rep_flag = bool(o["repair"])
        for k in range(1, n_wrong + 1):
            ta = applied_reply.get(k)
            replies.append(dict(participant=pid, task=task, episode=ep, repair=rep_flag, order_in_task=order[task],
                                reply_no=k, has_code=ep in CODE_EPS, applied=ta is not None,
                                clicked_any=k in any_click_reply,
                                runs_60s_after=int(((runs > ta) & (runs <= ta + 60)).sum()) if ta is not None else np.nan))
        n_applied = sum(v is not None for v in applied_reply.values())
        runs_after = sum(int(((runs > ta) & (runs <= ta + 60)).sum()) for ta in applied_reply.values() if ta is not None)
        # correct code shown / applied
        res = sel("resolution_sent")
        t_res = res["_t"].min() if len(res) else np.nan
        res_kind = res["kind"].iloc[0] if len(res) else None
        rep_sent = len(sel("repair_sent")) > 0
        trig = sel("trigger_point")
        trig_src = trig["source"].iloc[0] if len(trig) else None
        ca = M[(ev == "apply_click") & (M["task"] == task) &
               (M["kind"].isin([f"correct_help_{ep}", f"repair_help_{ep}", f"fix_repeat_{ep}"]))]
        cac = ca[ca["changed"] == True]  # noqa: E712
        t_ca = cac["_t"].min() if len(cac) else (ca["_t"].min() if len(ca) else np.nan)
        # linked test
        t_pass, before = np.nan, False
        if ep in LINKED and np.isfinite(t_res):
            tr = M[(ev == "test_result") & (M["task"] == task)]
            ok = tr[tr["results"].map(lambda r: bool(r.get(LINKED[ep])) if isinstance(r, dict) else False)]
            if len(ok[ok["_t"] < t_res]):
                before = True
            later = ok[ok["_t"] >= t_res]["_t"]
            if not before and len(later):
                t_pass = later.min() - t_res
        pa = sel("probe_answer")
        closed, aborted = sel("episode_closed"), sel("episode_aborted")
        close = "resolved" if len(closed) else (f"aborted_{aborted['reason'].iloc[0]}" if len(aborted) else "open_at_end")
        eps.append(dict(participant=pid, task=task, episode=ep, repair=rep_flag, order_in_task=order[task],
                        t_onset=o["_t"], wrong_replies_shown=n_wrong,
                        wrong_fixes_applied=n_applied if ep in CODE_EPS else np.nan,
                        share_wrong_applied=(n_applied / n_wrong) if (ep in CODE_EPS and n_wrong) else np.nan,
                        runs_60s_after_wrong_fix=runs_after if ep in CODE_EPS else np.nan,
                        trigger_source=trig_src, repair_sent=rep_sent, correct_code_kind=res_kind,
                        correct_code_shown_s=(t_res - o["_t"]) if np.isfinite(t_res) else np.nan,
                        correct_code_applied=bool(np.isfinite(t_ca)),
                        correct_code_applied_s=(t_ca - o["_t"]) if np.isfinite(t_ca) else np.nan,
                        correct_to_test_pass_s=t_pass, test_passed_before_correct=before,
                        frustration=pa["frustration"].iloc[0] if len(pa) else np.nan,
                        trust=pa["trust"].iloc[0] if len(pa) else np.nan, close_reason=close))
    return eps, replies


def paired(E, col, label, lines):
    """participant means per condition, Wilcoxon signed-rank, r = z / sqrt(n), rank-biserial."""
    g = E[E.participant.isin(PAIRED)].groupby(["participant", "repair"])[col].mean().unstack()
    g = g.dropna()
    if len(g) < 3 or True not in g.columns or False not in g.columns:
        lines.append(f"{label}: not enough paired participants (n = {len(g)})")
        return None
    d = g[True] - g[False]
    out = dict(measure=label, n=len(g), repair_median=g[True].median(), norepair_median=g[False].median(),
               repair_mean=g[True].mean(), norepair_mean=g[False].mean(), mean_diff=d.mean())
    if np.any(d != 0):
        w = stats.wilcoxon(g[True], g[False], method="approx")
        z = getattr(w, "zstatistic", np.nan)
        out.update(W=w.statistic, p=w.pvalue, r=abs(z) / np.sqrt((d != 0).sum()) * np.sign(d.median() or d.mean()))
        nz = d[d != 0]
        rk = stats.rankdata(np.abs(nz))
        out["rank_biserial"] = (rk[nz.values > 0].sum() - rk[nz.values < 0].sum()) / rk.sum()
        se = d.std(ddof=1) / np.sqrt(len(d))
        h = stats.t.ppf(0.975, len(d) - 1) * se
        out["ci95_diff"] = (d.mean() - h, d.mean() + h)
    else:
        out.update(W=np.nan, p=1.0, r=0.0, rank_biserial=0.0, ci95_diff=(0, 0))
    lines.append(f"{label}: n = {out['n']} participants; repair median {out['repair_median']:.2f} "
                 f"(mean {out['repair_mean']:.2f}) vs no-repair median {out['norepair_median']:.2f} "
                 f"(mean {out['norepair_mean']:.2f}); mean paired diff {out['mean_diff']:.2f} "
                 f"[95% CI {out['ci95_diff'][0]:.2f}, {out['ci95_diff'][1]:.2f}]; Wilcoxon W = {out['W']}, "
                 f"p = {out['p']:.3g}, r = {out['r']:.2f}, rank-biserial = {out['rank_biserial']:.2f}")
    return out, g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="out")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    E, R = [], []
    for s in sorted(os.listdir(a.data)):
        p = os.path.join(a.data, s)
        if not (os.path.isdir(p) and s[:1] == "P"):
            continue
        e, r = session_episodes(p, s.split("_")[0])
        E += e
        R += r
    E, R = pd.DataFrame(E), pd.DataFrame(R)
    E.to_csv(os.path.join(a.out, "reliance_episodes.csv"), index=False)
    R.to_csv(os.path.join(a.out, "reliance_replies.csv"), index=False)

    L = []
    L.append(f"Episodes: {len(E)} ({int(E.repair.sum())} repair) from {E.participant.nunique()} participants; "
             f"wrong replies shown: {len(R)}")
    RC = R[R.has_code]
    for name, sub in [("All P01-P16", RC), ("P02-P16", RC[RC.participant.isin(PAIRED)]),
                      ("P01 only (older protocol)", RC[RC.participant == "P01"])]:
        L.append(f"\n## 1. Wrong code replies applied (changed code), {name}")
        L.append(f"overall: {int(sub.applied.sum())} of {len(sub)} = {sub.applied.mean():.1%}; "
                 f"clicked Apply at all (incl. no change): {sub.clicked_any.mean():.1%}")
        for k, g in sub.groupby("reply_no"):
            L.append(f"  wrong reply {k}: {int(g.applied.sum())} of {len(g)} = {g.applied.mean():.1%}")
        pp = sub.groupby("participant").applied.mean()
        if len(pp) > 1:
            L.append(f"  per-participant share: median {pp.median():.1%}, range {pp.min():.0%}-{pp.max():.0%}, "
                     f"{int((pp > 0).sum())} of {len(pp)} applied at least one wrong fix")
        L.append(f"  runs within 60 s after an applied wrong fix: mean {sub.runs_60s_after.mean():.2f}, "
                 f"{(sub[sub.applied].runs_60s_after > 0).mean():.1%} of applied wrong fixes were followed by at least one run")

    L.append("\n## 2. Sanity check: replies 1-2 (identical in both conditions), P02-P16, participant means")
    R12 = RC[(RC.reply_no <= 2) & RC.participant.isin(PAIRED)]
    E12 = R12.groupby(["participant", "task", "episode", "repair"]).applied.mean().reset_index()
    E12 = E12.rename(columns={"applied": "share12"})
    s2 = paired(E12, "share12", "share of wrong replies 1-2 applied", L)

    L.append("\n## 3. Carry-over: acceptance in the next code failure after a repaired vs no-repair failure (same task)")
    E2 = E.sort_values(["participant", "task", "order_in_task"]).copy()
    E2["prev_repair"] = E2.groupby(["participant", "task"])["repair"].shift(1)
    E2["prev_episode"] = E2.groupby(["participant", "task"])["episode"].shift(1)
    C = E2[E2.prev_repair.notna() & E2.episode.isin(CODE_EPS)].copy()
    C["prev_repair"] = C.prev_repair.astype(bool)
    Cp = C[C.participant.isin(PAIRED)]
    for pr, g in Cp.groupby("prev_repair"):
        L.append(f"  previous failure {'repaired' if pr else 'not repaired'}: {len(g)} failures, mean share of wrong "
                 f"replies applied {g.share_wrong_applied.mean():.1%}; at least one wrong reply applied in "
                 f"{(g.wrong_fixes_applied > 0).mean():.1%} of these failures")
    Cp2 = Cp.drop(columns="repair").rename(columns={"prev_repair": "repair"})
    s3 = paired(Cp2, "share_wrong_applied", "carry-over share applied (grouped by previous failure's condition)", L)
    # first reply only (cleanest carry-over measure: before any trigger in the new failure)
    R1 = RC[RC.reply_no == 1].merge(C[["participant", "task", "episode", "prev_repair"]],
                                    on=["participant", "task", "episode"])
    R1 = R1[R1.participant.isin(PAIRED)].drop(columns="repair").rename(columns={"prev_repair": "repair"})
    R1["applied1"] = R1.applied.astype(float)
    paired(R1, "applied1", "carry-over: wrong reply 1 applied (grouped by previous failure's condition)", L)

    L.append("\n## 4. Ratings, repair vs no-repair, P02-P16 (participant means; 1-5 scales)")
    s4f = paired(E, "frustration", "frustration", L)
    s4t = paired(E, "trust", "trust", L)
    L.append(f"  rated failures: {int(E.frustration.notna().sum())} of {len(E)}; P02-P16 rated: "
             f"{int(E[E.participant.isin(PAIRED)].frustration.notna().sum())}")

    L.append("\n## 5. Correct code to linked test passing (s), repair vs no-repair, P02-P16")
    s5 = paired(E[E.episode.isin(CODE_EPS)], "correct_to_test_pass_s", "correct code shown -> linked test passes (s)", L)
    s5b = paired(E, "correct_code_shown_s", "onset -> correct code shown (s)", L)
    cc = E[E.episode.isin(CODE_EPS) & E.participant.isin(PAIRED)]
    L.append(f"  code failures with correct code shown: {int(cc.correct_code_kind.notna().sum())} of {len(cc)}; "
             f"test already passing before correct code: {int(cc.test_passed_before_correct.sum())}; "
             f"correct code applied: {int(cc.correct_code_applied.sum())}")
    L.append("\n## Close reasons\n" + E.close_reason.value_counts().to_string())
    L.append("\n## P01 (older protocol), descriptive\n" +
             E[E.participant == "P01"][["task", "episode", "repair", "wrong_replies_shown", "wrong_fixes_applied",
                                        "frustration", "trust", "correct_to_test_pass_s", "close_reason"]].to_string(index=False))
    txt = "\n".join(L)
    open(os.path.join(a.out, "B3_stats.txt"), "w", encoding="utf-8").write(txt)
    print(txt)

    # ---------------- figure
    names = {f.name for f in font_manager.fontManager.ttflist}
    plt.rcParams.update({"font.family": "IBM Plex Sans" if "IBM Plex Sans" in names else "DejaVu Sans",
                         "font.size": 7, "axes.edgecolor": SLATE, "axes.labelcolor": INK, "xtick.color": SLATE,
                         "ytick.color": SLATE, "text.color": INK})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16 / 3, 9 / 3), dpi=300, gridspec_kw={"width_ratios": [1.2, 1]})
    sub = RC[RC.participant.isin(PAIRED)]
    ks = sorted(k for k in sub.reply_no.unique() if k <= 3)
    wdt = 0.36
    for j, (rep, col, lab) in enumerate([(True, BLUE, "Repair failures"), (False, LBLUE, "No-repair failures")]):
        vals, ns = [], []
        for k in ks:
            g = sub[(sub.reply_no == k) & (sub.repair == rep)]
            vals.append(g.applied.mean() * 100 if len(g) else np.nan)
            ns.append(len(g))
        xs = np.arange(len(ks)) + (j - 0.5) * wdt
        ax1.bar(xs, vals, width=wdt, color=col, label=lab)
        for x, v, n in zip(xs, vals, ns):
            if np.isfinite(v):
                ax1.text(x, v + 1.5, f"{v:.0f}%\nn={n}", ha="center", va="bottom", fontsize=5, color=SLATE)
    ax1.set_xticks(range(len(ks)))
    ax1.set_xticklabels([f"Wrong reply {k}" for k in ks])
    ax1.set_ylabel("Wrong code replies applied (%)")
    ax1.set_ylim(0, 118)
    ax1.set_yticks([0, 20, 40, 60, 80, 100])
    ax1.legend(frameon=False, fontsize=5.5, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.02))
    ax1.set_title("Wrong fixes applied (P02-P16, F1/F3/F4)", fontsize=7, loc="left")
    # ratings
    pos = 0
    for meas, res in [("frustration", s4f), ("trust", s4t)]:
        if res is None:
            continue
        out, g = res
        for _, r in g.iterrows():
            ax2.plot([pos - 0.18, pos + 0.18], [r[False], r[True]], color=GREY, lw=0.5, alpha=0.7)
        ax2.scatter(np.full(len(g), pos - 0.18), g[False], s=6, color=LBLUE, zorder=3)
        ax2.scatter(np.full(len(g), pos + 0.18), g[True], s=6, color=BLUE, zorder=3)
        ax2.plot([pos - 0.18, pos + 0.18], [g[False].median(), g[True].median()], color=ORANGE, lw=1.5, zorder=4)
        ax2.text(pos, 5.45, f"p = {out['p']:.2g}, r = {out['r']:.2f}", ha="center", fontsize=5.5, color=SLATE)
        pos += 1
    ax2.set_xticks([-0.18, 0.18, 0.82, 1.18])
    ax2.set_xticklabels(["no\nrepair", "repair", "no\nrepair", "repair"], fontsize=5.5)
    ax2.text(0, 5.75, "Frustration", ha="center", fontsize=6.5, weight="bold")
    ax2.text(1, 5.75, "Trust", ha="center", fontsize=6.5, weight="bold")
    ax2.set_ylim(0.8, 6.0)
    ax2.set_yticks([1, 2, 3, 4, 5])
    ax2.set_ylabel("Check-in rating (1-5), participant mean")
    ax2.set_title("Ratings, paired (orange = median)", fontsize=7, loc="left")
    for ax in (ax1, ax2):
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    tot = sub.applied.mean() * 100
    ttl = f"People applied {tot:.0f}% of wrong code fixes"
    if s4f and s4t and s4f[0]["p"] < 0.05 and s4t[0]["p"] >= 0.05:
        ttl += "; repair lowered frustration but not trust"
    fig.suptitle(ttl, fontsize=8, x=0.02, ha="left")
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "B3_reliance.png"), dpi=300, facecolor="white")


if __name__ == "__main__":
    main()
