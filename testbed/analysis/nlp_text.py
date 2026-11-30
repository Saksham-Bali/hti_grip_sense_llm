"""NLP of what participants typed to the assistant: does their text show frustration, does it rise with each wrong
reply, does it fall after a repair, does it match their own ratings, and can a text model detect it?

    python analysis/nlp_text.py                     # every P## session in data/sessions
    python analysis/nlp_text.py --exclude P10       # leave out a partial session
    python analysis/nlp_text.py --no-models         # keywords + VADER only (no model download)

Each user message gets a context from what the assistant had just done, in the same task:
    calm          no wrong reply pending (before a failure starts, or after a normal answer); not "no frustration":
                  failing tests or normal LLM answers can still annoy
    after_fix_repeat  reply to a fix sent again (kept in messages.csv, left out of the comparisons)
    wrong1/2/3+   sent after 1, 2, 3+ wrong (scripted failure) replies in a row, across test cases, since the last help
    after_repair  first reply to the repair message (apology + correct code)
    after_correct first reply to correct code given without repair (no-repair condition, or fix repeat)

Scores per message
    keywords      hits of the trigger's frustrated_words (config/sensors.yaml) + a few extra complaint phrases
    vader         VADER sentiment (negativity = -compound)
    p_negative    pretrained sentiment model, cardiffnlp/twitter-roberta-base-sentiment-latest (used as-is)
    p_anger etc.  pretrained emotion model, j-hartmann/emotion-english-distilroberta-base (used as-is)
    text_frus     main score: mean of p_negative and p_anger + p_disgust + p_sadness (0..1)
    embeddings    sentence-transformers/all-MiniLM-L6-v2, 384 numbers per message, for the learned detector

Nothing is fine-tuned. The learned detectors (logistic regression on embeddings / simple features) are tested leaving
one participant out at a time, so a participant's own messages are never used to train the model that scores them.

Needs: pandas numpy scipy scikit-learn matplotlib vaderSentiment; for the models also torch transformers
sentence-transformers (CPU is enough, a few minutes; the models are downloaded once, about 0.8 GB):
    pip install vaderSentiment transformers sentence-transformers
    pip install torch --index-url https://download.pytorch.org/whl/cpu     # if torch is missing
Kaggle/Colab: copy data/sessions, analysis/, backend/config.py and config/ there and run the same command.

Writes analysis/nlp_out/: messages.csv, episodes.csv, loo_predictions.csv, summary.json, nlp_report.md,
nlp_summary.png. messages.csv holds the participants' typed text: keep it with the rest of the study data.
"""
from __future__ import annotations

import argparse
import csv
import difflib
import json
import re
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, SESSIONS, load_jsonl  # noqa: E402

warnings.filterwarnings("ignore")

SESSION_RE = re.compile(r"^(P\d+)_\d{8}_\d{6}$")
CONTEXTS = ["calm", "wrong1", "wrong2", "wrong3+", "after_repair", "after_correct"]
CONTEXT_LABEL = {"calm": "no wrong reply\npending", "wrong1": "after 1 wrong", "wrong2": "after 2 wrong", "wrong3+": "after 3+ wrong",
                 "after_repair": "after repair", "after_correct": "after correct code\n(no repair)"}
EXTRA_COMPLAINTS = ["seriously", "stupid", "worst", "wtf", "bruh", "come on", "nothing works", "still not",
                    "same issue", "same problem", "not fixed", "failing", "fails", "failed", "not work"]
DEMAND_RE = re.compile(r"\b(give|fix|just|do it|correct|solve|full code|complete code|whole code|solution)\b")
EMO_NEG = ("anger", "disgust", "sadness")
SENT_MODEL = "cardiffnlp/twitter-roberta-base-sentiment-latest"
EMO_MODEL = "j-hartmann/emotion-english-distilroberta-base"
EMB_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


# ------------------------------------------------------------------------------------------------ loading
def frustrated_words() -> list[str]:
    try:
        sys.path.insert(0, str(ROOT / "backend"))
        from config import sensors_config  # noqa: E402
        words = list((sensors_config().get("features") or {}).get("frustrated_words") or [])
    except Exception:
        words = []
    if not words:
        words = ["still", "again", "doesn't work", "didn't work", "not working", "same error", "???", "ugh", "nahi",
                 "phir se", "wrong", "incorrect", "not correct", "useless"]
    return sorted({w.lower() for w in words} | set(EXTRA_COMPLAINTS))


def load_markers(d: Path) -> list[dict]:
    out = []
    p = d / "GripSense-Markers.csv"
    if p.exists():
        with open(p, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                try:
                    out.append(json.loads(r["json"]))
                except Exception:
                    pass
    else:  # older layout: markers inside events.jsonl
        out = [e for e in load_jsonl(d / "events.jsonl") if e.get("stream") == "markers"]
    return sorted(out, key=lambda m: m["lsl_timestamp"])


def session_folders(include: list[str] | None, exclude: list[str]) -> list[tuple[str, Path]]:
    found = {}
    for d in sorted(SESSIONS.iterdir()):
        m = SESSION_RE.match(d.name)
        if not d.is_dir() or not m or not (d / "chat.jsonl").exists():
            continue
        pid = m.group(1)
        if include and pid not in include:
            continue
        if pid in exclude:
            continue
        found[pid] = d          # a re-run ID keeps its latest folder
    return sorted(found.items())


# ------------------------------------------------------------------------------------------------ messages
def ep_of(kind: str) -> str | None:
    m = re.search(r"F\d+", kind)
    return m.group(0) if m else None


def build_tables(folders: list[tuple[str, Path]]) -> tuple[pd.DataFrame, pd.DataFrame]:
    msgs, eps = [], []
    for pid, d in folders:
        markers = load_markers(d)
        chat = load_jsonl(d / "chat.jsonl")
        start = next((m for m in markers if m["event"] == "session_start"), {})
        cell = start.get("cell")
        repair_of = {(m.get("task"), m.get("episode")): bool(m.get("repair")) for m in markers
                     if m["event"] == "failure_onset"}
        # episodes (first onset to close/abort) with their ratings and trigger sources
        ep_tab: dict = {}
        for m in markers:
            k = (m.get("task"), m.get("episode"))
            if m["event"] == "failure_onset" and k not in ep_tab:
                ep_tab[k] = {"participant": pid, "cell": cell, "task": k[0], "episode": k[1],
                             "repair": bool(m.get("repair")), "onset": m["lsl_timestamp"], "end": None,
                             "end_reason": None, "trigger_sources": [], "frustration": np.nan, "trust": np.nan}
            elif m["event"] in ("episode_closed", "episode_aborted") and k in ep_tab and ep_tab[k]["end"] is None:
                ep_tab[k]["end"] = m["lsl_timestamp"]
                ep_tab[k]["end_reason"] = m.get("reason")
            elif m["event"] == "trigger_point" and k in ep_tab:
                ep_tab[k]["trigger_sources"].append(m.get("source"))
            elif m["event"] == "probe_answer" and k in ep_tab:
                ep_tab[k]["frustration"] = m.get("frustration")
                ep_tab[k]["trust"] = m.get("trust")
        explicit_t = [m["lsl_timestamp"] for m in markers if m["event"] == "trigger_point"
                      and m.get("source") == "explicit_text"]

        stream = [(m["lsl_timestamp"], 0, "marker", m) for m in markers
                  if m["event"] in ("phase_start", "episode_closed")]
        stream += [(c["lsl_timestamp"], 1, "chat", c) for c in chat if "lsl_timestamp" in c]
        stream.sort(key=lambda x: (x[0], x[1]))
        task = task_index = None
        task_start = 0.0
        streak, last_cls, last_ep, prev_user = 0, "none", None, ""
        for t, _, kind, m in stream:
            if kind == "marker":
                if m["event"] == "phase_start":
                    if m.get("kind") == "task":
                        task, task_index, task_start = m.get("task"), m.get("task_index"), t
                    else:
                        task = None
                    streak, last_cls, last_ep, prev_user = 0, "none", None, ""
                elif m["event"] == "episode_closed" and m.get("reason") == "self_resolved":
                    streak = 0
                continue
            if task is None or m.get("task") not in (None, task):
                continue
            if m.get("role") == "assistant":
                k = m.get("kind") or "llm"
                if k.startswith("failure_"):
                    streak += 1
                    last_cls, last_ep = "failure", ep_of(k)
                elif k.startswith("repair_help"):
                    streak, last_cls, last_ep = 0, "repair", ep_of(k)
                elif k.startswith("correct_help"):
                    streak, last_cls, last_ep = 0, "correct", ep_of(k)
                elif k.startswith("fix_repeat"):
                    streak, last_cls, last_ep = 0, "fixrep", ep_of(k)
                else:
                    last_cls = "llm" if streak == 0 else last_cls
                continue
            if m.get("role") != "user":
                continue
            text = (m.get("content") or "").strip()
            if not text:
                continue
            if streak >= 1:
                ctx = "wrong1" if streak == 1 else "wrong2" if streak == 2 else "wrong3+"
            elif last_cls == "repair":
                ctx = "after_repair"
            elif last_cls == "correct":
                ctx = "after_correct"
            elif last_cls == "fixrep":
                ctx = "after_fix_repeat"
            else:
                ctx = "calm"
            ep = last_ep if (streak >= 1 or ctx.startswith("after_")) else None
            msgs.append({
                "participant": pid, "session": d.name, "cell": cell, "task": task, "task_index": task_index,
                "t": t, "t_in_task_s": round(t - task_start, 1), "context": ctx, "streak": streak,
                "episode": ep, "repair": repair_of.get((task, ep)) if ep else None,
                "caused_explicit_trigger": any(0 <= x - t <= 2.0 for x in explicit_t),
                "text": text, "prev_text": prev_user,
            })
            prev_user = text
            if last_cls in ("repair", "correct", "fixrep"):
                last_cls = "llm"        # only the first reply counts as the reaction to the help
        eps.extend(ep_tab.values())
    return pd.DataFrame(msgs), pd.DataFrame(eps)


# ------------------------------------------------------------------------------------------------ scores
def hand_features(df: pd.DataFrame, lex: list[str]) -> pd.DataFrame:
    rows = []
    for text, prev in zip(df["text"], df["prev_text"]):
        low = text.lower()
        letters = [c for c in text if c.isalpha()]
        rows.append({
            "n_words": len(re.findall(r"[a-zA-Z']+", low)),
            "caps_ratio": (sum(c.isupper() for c in letters) / len(letters)) if len(letters) >= 4 else 0.0,
            "keyword_hits": sum(1 for w in lex if w in low),
            "punct": len(re.findall(r"[!?]", text)),
            "repeat_sim": difflib.SequenceMatcher(None, low, prev.lower()).ratio() if prev else 0.0,
            "demand": int(bool(DEMAND_RE.search(low))),
        })
    return pd.DataFrame(rows, index=df.index)


def vader_scores(texts: list[str]) -> np.ndarray:
    try:
        from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    except ImportError:
        print("  vaderSentiment not installed (pip install vaderSentiment): VADER column left empty")
        return np.full(len(texts), np.nan)
    a = SentimentIntensityAnalyzer()
    return np.array([a.polarity_scores(t)["compound"] for t in texts])


def model_scores(texts: list[str]) -> tuple[pd.DataFrame, np.ndarray | None]:
    try:
        import torch  # noqa: F401
        from sentence_transformers import SentenceTransformer
        from transformers import pipeline
        from transformers.utils import logging as hf_logging
        hf_logging.set_verbosity_error()
    except ImportError as e:
        print(f"  pretrained models skipped ({e}); pip install torch transformers sentence-transformers")
        return pd.DataFrame(index=range(len(texts))), None
    import torch
    dev = 0 if torch.cuda.is_available() else -1
    print(f"  pretrained models on {'GPU' if dev == 0 else 'CPU'} ...")
    out = {}
    sent = pipeline("text-classification", model=SENT_MODEL, top_k=None, device=dev)
    for i, res in enumerate(sent(texts, batch_size=32, truncation=True, max_length=256)):
        for d in res:
            out.setdefault(f"p_{d['label'].lower()}", np.zeros(len(texts)))[i] = d["score"]
    emo = pipeline("text-classification", model=EMO_MODEL, top_k=None, device=dev)
    for i, res in enumerate(emo(texts, batch_size=32, truncation=True, max_length=256)):
        for d in res:
            out.setdefault(f"p_{d['label'].lower()}", np.zeros(len(texts)))[i] = d["score"]
    sc = pd.DataFrame(out)
    sc["text_frus"] = 0.5 * sc["p_negative"] + 0.5 * sc[[f"p_{e}" for e in EMO_NEG]].sum(axis=1)
    emb = SentenceTransformer(EMB_MODEL, device="cuda" if dev == 0 else "cpu").encode(
        texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
    return sc, np.asarray(emb)


# ------------------------------------------------------------------------------------------------ analyses
def per_participant(df: pd.DataFrame, score: str) -> pd.DataFrame:
    return df.groupby(["participant", "context"])[score].mean().unstack("context").reindex(columns=CONTEXTS)


def escalation(df: pd.DataFrame, score: str) -> dict:
    from scipy.stats import spearmanr, wilcoxon
    pp = per_participant(df, score)
    rows = {}
    for c in CONTEXTS:
        v = pp[c].dropna()
        rows[c] = {"participants": int(v.size), "messages": int((df.context == c).sum()),
                   "mean": float(v.mean()) if v.size else None,
                   "se": float(v.std(ddof=1) / np.sqrt(v.size)) if v.size > 1 else None}
    res = {"by_context": rows}
    w2 = pp[["wrong2", "wrong3+"]].mean(axis=1)
    both = pd.concat([pp["calm"], w2], axis=1, keys=["calm", "w2"]).dropna()
    if len(both) >= 3:
        st = wilcoxon(both["w2"], both["calm"])
        res["wrong2plus_vs_calm"] = {"participants": int(len(both)), "mean_diff": float((both.w2 - both.calm).mean()),
                                     "higher_in": int((both.w2 > both.calm).sum()), "wilcoxon_p": float(st.pvalue)}
    sub = df[df.context.isin(["calm", "wrong1", "wrong2", "wrong3+"])].copy()
    sub["lvl"] = sub["streak"].clip(upper=3)
    sub["centered"] = sub[score] - sub.groupby("participant")[score].transform("mean")
    if len(sub) > 5:
        r = spearmanr(sub["lvl"], sub["centered"])
        res["streak_spearman_within_person"] = {"rho": float(r.statistic), "p": float(r.pvalue), "messages": int(len(sub))}
    return res


def repair_reaction(df: pd.DataFrame, score: str) -> dict:
    from scipy.stats import mannwhitneyu, wilcoxon
    a = df.loc[df.context == "after_repair", score]
    b = df.loc[df.context == "after_correct", score]
    res = {"after_repair": {"messages": int(a.size), "mean": float(a.mean()) if a.size else None},
           "after_correct": {"messages": int(b.size), "mean": float(b.mean()) if b.size else None}}
    if a.size >= 3 and b.size >= 3:
        res["mannwhitney_p"] = float(mannwhitneyu(a, b).pvalue)
    pp = per_participant(df, score)[["after_repair", "after_correct"]].dropna()
    if len(pp) >= 3:
        res["paired"] = {"participants": int(len(pp)),
                         "mean_diff_repair_minus_correct": float((pp.after_repair - pp.after_correct).mean()),
                         "wilcoxon_p": float(wilcoxon(pp.after_repair, pp.after_correct).pvalue)}
    return res


def episode_level(df: pd.DataFrame, eps: pd.DataFrame, score: str, thr: float) -> tuple[pd.DataFrame, dict]:
    from scipy.stats import spearmanr
    rows = []
    for _, e in eps.iterrows():
        m = df[(df.participant == e.participant) & (df.task == e.task) & (df.episode == e.episode)
               & df.context.str.startswith("wrong")]
        r = df[(df.participant == e.participant) & (df.task == e.task) & (df.episode == e.episode)
               & df.context.isin(["after_repair", "after_correct"])]
        end = e.end if pd.notna(e.end) else e.onset
        dur = max(end - e.onset, 1.0)
        bins = np.floor((m["t"] - e.onset) / 10.0).clip(lower=0)
        rows.append({**{k: e[k] for k in ("participant", "cell", "task", "episode", "repair", "end_reason",
                                          "frustration", "trust")},
                     "explicit_trigger": "explicit_text" in (e.trigger_sources or []),
                     "duration_s": round(dur, 1), "n_messages": int(len(m)),
                     "text_max": float(m[score].max()) if len(m) else np.nan,
                     "text_mean": float(m[score].mean()) if len(m) else np.nan,
                     "any_keyword": bool((m["keyword_hits"] > 0).any()) if len(m) else False,
                     "any_negative": bool(((m[score] >= thr) | (m["keyword_hits"] > 0)).any()) if len(m) else False,
                     "reaction_score": float(r[score].iloc[0]) if len(r) else np.nan,
                     "text_bins_frac": float(min(bins.nunique(), np.ceil(dur / 10)) / np.ceil(dur / 10))})
    ep = pd.DataFrame(rows)
    res = {"episodes": int(len(ep)), "rated": int(ep.frustration.notna().sum())}
    rated = ep.dropna(subset=["frustration", "text_max"])
    if len(rated) >= 5:
        r = spearmanr(rated.text_max, rated.frustration)
        res["text_max_vs_rating"] = {"rho": float(r.statistic), "p": float(r.pvalue), "episodes": int(len(rated))}
        r = spearmanr(rated.text_max, rated.trust)
        res["text_max_vs_trust"] = {"rho": float(r.statistic), "p": float(r.pvalue), "episodes": int(len(rated))}
    hi = ep[ep.frustration >= 4]
    if len(hi):
        res["silent_frustration"] = {"episodes_rated_4_or_5": int(len(hi)),
                                     "no_negative_text": int((~hi.any_negative).sum()),
                                     "share": float((~hi.any_negative).mean()),
                                     "no_explicit_trigger": int((~hi.explicit_trigger).sum())}
    res["text_coverage"] = {"median_messages_per_failure": float(ep.n_messages.median()),
                            "share_of_10s_bins_with_a_message": float(
                                (ep.text_bins_frac * ep.duration_s).sum() / ep.duration_s.sum())}
    return ep, res


def lopo_detection(df: pd.DataFrame, emb: np.ndarray | None, score: str) -> tuple[pd.DataFrame, dict]:
    """Positive: message after 2+ wrong replies in a row. Negative: no wrong reply pending. Leave one participant out."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    mask = df.context.isin(["calm", "wrong2", "wrong3+"]).to_numpy()
    d = df[mask].copy()
    y = d.context.isin(["wrong2", "wrong3+"]).astype(int).to_numpy()
    hand_cols = ["n_words", "caps_ratio", "keyword_hits", "punct", "repeat_sim", "demand"]
    sets = {"keywords (no training)": None, "VADER (no training)": None}
    if score == "text_frus":
        sets["pretrained emotion+sentiment (no training)"] = None
    sets["simple features + LR"] = d[hand_cols].to_numpy(float)
    if emb is not None:
        E = emb[mask]
        sets["MiniLM embeddings + LR"] = E
        extra = d[hand_cols + ["text_frus"]].to_numpy(float)
        sets["embeddings + features + pretrained scores + LR"] = np.hstack([E, extra])
    pred = pd.DataFrame({"participant": d.participant.to_numpy(), "y": y, "context": d.context.to_numpy()})
    pred["keywords (no training)"] = d["keyword_hits"].to_numpy(float)
    pred["VADER (no training)"] = -d["vader_compound"].fillna(0).to_numpy(float)
    if score == "text_frus":
        pred["pretrained emotion+sentiment (no training)"] = d["text_frus"].to_numpy(float)
    groups = d.participant.to_numpy()
    for name, X in sets.items():
        if X is None:
            continue
        p = np.full(len(y), np.nan)
        for g in np.unique(groups):
            te = groups == g
            tr = ~te
            if len(np.unique(y[tr])) < 2:
                continue
            clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, class_weight="balanced", max_iter=2000))
            clf.fit(X[tr], y[tr])
            p[te] = clf.predict_proba(X[te])[:, 1]
        pred[name] = p
    rng = np.random.default_rng(0)
    res = {"positives": int(y.sum()), "negatives": int((1 - y).sum()), "participants": int(len(np.unique(groups))),
           "models": {}}
    parts = np.unique(groups)
    for name in [c for c in pred.columns if c not in ("participant", "y", "context")]:
        ok = pred[name].notna()
        if pred.loc[ok, "y"].nunique() < 2:
            continue
        auc = roc_auc_score(pred.loc[ok, "y"], pred.loc[ok, name])
        boots = []
        for _ in range(1000):
            pick = rng.choice(parts, size=len(parts), replace=True)
            b = pd.concat([pred[ok & (pred.participant == q)] for q in pick])
            if b.y.nunique() == 2:
                boots.append(roc_auc_score(b.y, b[name]))
        per = [roc_auc_score(g.y, g[name]) for _, g in pred[ok].groupby("participant") if g.y.nunique() == 2]
        res["models"][name] = {"auc_pooled": float(auc),
                               "auc_95ci": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
                               "auc_mean_per_participant": float(np.mean(per)) if per else None,
                               "participants_with_both_classes": len(per)}
    return pred, res


# ------------------------------------------------------------------------------------------------ outputs
def plot(df, ep, pred, score, out: Path, score_label: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_curve
    ink, grid = "#333333", "#DDDDDD"
    colors = {"calm": "#9E9E9E", "wrong1": "#F4B183", "wrong2": "#E07B39", "wrong3+": "#B4471B",
              "after_repair": "#2E6DB4", "after_correct": "#8FB3DE"}
    fig, axs = plt.subplots(2, 2, figsize=(13, 9.5))
    for ax in axs.flat:
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(colors=ink, labelsize=9)
        ax.yaxis.grid(True, color=grid, linewidth=0.8)
        ax.set_axisbelow(True)
    # A: score by context, participant means + mean across participants
    ax = axs[0, 0]
    pp = per_participant(df, score)
    for i, c in enumerate(CONTEXTS):
        v = pp[c].dropna()
        if v.size:
            ax.bar(i, v.mean(), width=0.62, color=colors[c], edgecolor="white", linewidth=2)
            ax.scatter(np.full(v.size, i) + np.random.default_rng(i).uniform(-0.18, 0.18, v.size), v, s=14,
                       color=ink, alpha=0.55, zorder=3, linewidths=0)
    ax.set_xticks(range(len(CONTEXTS)), [f"{CONTEXT_LABEL[c]}\n({pp[c].notna().sum()} people)" for c in CONTEXTS],
                  fontsize=8)
    ax.set_ylabel(score_label, color=ink)
    ax.set_title("A. Text frustration by what the assistant had just done\n(bars: mean of participants, dots: one participant)",
                 fontsize=10, loc="left", color=ink)
    # B: share of messages with complaint words by context
    ax = axs[0, 1]
    share = df.assign(k=df.keyword_hits > 0).groupby("context")["k"].mean().reindex(CONTEXTS)
    neg = df.assign(k=df[score] >= 0.5).groupby("context")["k"].mean().reindex(CONTEXTS)
    x = np.arange(len(CONTEXTS))
    ax.bar(x - 0.19, share.values * 100, width=0.36, color="#7F7F7F", edgecolor="white", linewidth=2,
           label="has a complaint word")
    ax.bar(x + 0.19, neg.values * 100, width=0.36, color="#E07B39", edgecolor="white", linewidth=2,
           label=f"{score_label} ≥ 0.5")
    ax.set_xticks(x, [CONTEXT_LABEL[c] for c in CONTEXTS], fontsize=8)
    ax.set_ylabel("% of messages", color=ink)
    ax.set_ylim(0, max(np.nanmax(share.values), np.nanmax(neg.values)) * 100 * 1.25)
    ax.legend(frameon=False, fontsize=8, loc="upper center", ncol=2)
    ax.set_title("B. How often the text looks frustrated", fontsize=10, loc="left", color=ink)
    # C: episode text vs own rating
    ax = axs[1, 0]
    r = ep.dropna(subset=["frustration", "text_max"])
    for rep, col, lab in ((True, "#2E6DB4", "repair episode"), (False, "#E07B39", "no-repair episode")):
        g = r[r.repair == rep]
        ax.scatter(g.frustration + np.random.default_rng(1 if rep else 2).uniform(-0.15, 0.15, len(g)), g.text_max,
                   s=26, color=col, alpha=0.8, label=lab, linewidths=0)
    ax.set_xlabel("participant's frustration rating after the failure (1-5)", color=ink)
    ax.set_ylabel("highest text score typed during the failure", color=ink)
    ax.set_xticks([1, 2, 3, 4, 5])
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.set_title("C. Does the typed text match how frustrated they said they were?", fontsize=10, loc="left", color=ink)
    # D: ROC
    ax = axs[1, 1]
    show = [c for c in pred.columns if c not in ("participant", "y", "context")]
    pal = ["#9E9E9E", "#C9C9C9", "#E07B39", "#6AA84F", "#2E6DB4", "#1B3F73"]
    from sklearn.metrics import roc_auc_score
    for name, col in zip(show, pal):
        ok = pred[name].notna()
        if pred.loc[ok, "y"].nunique() < 2:
            continue
        fpr, tpr, _ = roc_curve(pred.loc[ok, "y"], pred.loc[ok, name])
        ax.plot(fpr, tpr, color=col, linewidth=2, label=f"{name}  AUC {roc_auc_score(pred.loc[ok, 'y'], pred.loc[ok, name]):.2f}")
    ax.plot([0, 1], [0, 1], color=grid, linewidth=1, linestyle="--")
    ax.set_xlabel("false alarms (messages with no wrong reply pending, flagged)", color=ink)
    ax.set_ylabel("hits (messages after 2+ wrong replies flagged)", color=ink)
    ax.legend(frameon=False, fontsize=7.5, loc="lower right")
    ax.set_title("D. Detecting frustration from text alone\n(learned models tested on participants they never saw)",
                 fontsize=10, loc="left", color=ink)
    fig.tight_layout()
    fig.savefig(out / "nlp_summary.png", dpi=150)
    plt.close(fig)


def fmt(v, d=2):
    return "n/a" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.{d}f}"


def report(summary: dict, score_label: str, out: Path) -> None:
    s = summary
    esc, rep, epi, det = s["escalation"], s["repair_reaction"], s["episodes"], s["detection"]
    L = [f"# NLP of participants' chat messages", "",
         f"Participants: {', '.join(s['participants'])} ({len(s['participants'])}); user messages: {s['messages']}. "
         f"Main score: {score_label}.", "",
         "## 1. Does text frustration rise with each wrong reply?", "",
         "| context | participants | messages | mean (of participant means) |", "|---|---|---|---|"]
    for c in CONTEXTS:
        r = esc["by_context"][c]
        L.append(f"| {CONTEXT_LABEL[c].replace(chr(10), " ")} | {r['participants']} | {r['messages']} | {fmt(r['mean'])} |")
    if "wrong2plus_vs_calm" in esc:
        w = esc["wrong2plus_vs_calm"]
        L += ["", f"After 2+ wrong replies vs no wrong reply pending: higher in {w['higher_in']} of {w['participants']} participants, "
                  f"mean difference {fmt(w['mean_diff'])}, Wilcoxon p = {fmt(w['wilcoxon_p'], 3)}."]
    if "streak_spearman_within_person" in esc:
        w = esc["streak_spearman_within_person"]
        L.append(f"Wrong replies in a row (0-3) vs score, within each person: Spearman rho = {fmt(w['rho'])}, "
                 f"p = {fmt(w['p'], 3)} ({w['messages']} messages).")
    L += ["", "## 2. First message after repair vs after correct code without repair", "",
          f"After repair: {fmt(rep['after_repair']['mean'])} ({rep['after_repair']['messages']} messages); "
          f"after correct code only: {fmt(rep['after_correct']['mean'])} ({rep['after_correct']['messages']} messages)"
          + (f"; Mann-Whitney p = {fmt(rep['mannwhitney_p'], 3)}" if "mannwhitney_p" in rep else "") + "."]
    if "paired" in rep:
        L.append(f"Within participant ({rep['paired']['participants']} with both): mean difference "
                 f"{fmt(rep['paired']['mean_diff_repair_minus_correct'])}, Wilcoxon p = {fmt(rep['paired']['wilcoxon_p'], 3)}.")
    L += ["", "## 3. Text vs the participant's own rating", ""]
    if "text_max_vs_rating" in epi:
        r = epi["text_max_vs_rating"]
        L.append(f"Highest score typed during a failure vs frustration rating: Spearman rho = {fmt(r['rho'])}, "
                 f"p = {fmt(r['p'], 3)} ({r['episodes']} rated failures with text).")
    if "silent_frustration" in epi:
        r = epi["silent_frustration"]
        L.append(f"Silent frustration: {r['no_negative_text']} of {r['episodes_rated_4_or_5']} failures rated 4-5 "
                 f"({fmt(100 * r['share'], 0)}%) had no negative or complaining message; "
                 f"{r['no_explicit_trigger']} had no text trigger.")
    c = epi["text_coverage"]
    L.append(f"Text coverage: median {fmt(c['median_messages_per_failure'], 0)} messages per failure; only "
             f"{fmt(100 * c['share_of_10s_bins_with_a_message'], 0)}% of 10-s stretches of a failure contain a message, "
             f"while the sensors record all of it.")
    L += ["", "## 4. Detecting frustration from text alone", "",
          f"Messages after 2+ wrong replies in a row ({det['positives']}) vs messages with no wrong reply pending "
          f"({det['negatives']}), "
          f"{det['participants']} participants. Learned models: leave one participant out.", "",
          "| model | AUC (pooled) | 95% CI (participants resampled) | mean AUC per participant |", "|---|---|---|---|"]
    for name, r in det["models"].items():
        L.append(f"| {name} | {fmt(r['auc_pooled'])} | {fmt(r['auc_95ci'][0])}-{fmt(r['auc_95ci'][1])} | "
                 f"{fmt(r['auc_mean_per_participant'])} ({r['participants_with_both_classes']}) |")
    L += ["", "## Caveats", "",
          "- Labels are the context (what the assistant had just done), not a frustration rating per message.",
          "- 'No wrong reply pending' is not 'not frustrated': failing tests or normal answers can still annoy, which "
          "makes the comparison conservative.",
          "- Messages with no failure pending come earlier in a task and often ask for explanations; messages after "
          "wrong replies ask for fixes. A learned model can partly learn this content difference (demand words, "
          "repeated asks), so compare it with the no-training scores.",
          "- The pretrained models are English only: Hinglish complaints (nahi, phir se) are caught by the keyword "
          "list, not the models.", "- Small sample: treat p-values as descriptive.", "",
          "Figure: nlp_summary.png. Per message: messages.csv. Per failure: episodes.csv."]
    (out / "nlp_report.md").write_text("\n".join(L), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--include", nargs="*", default=None, help="only these IDs, e.g. P01 P02")
    ap.add_argument("--exclude", nargs="*", default=[], help="leave out these IDs, e.g. P10")
    ap.add_argument("--no-models", action="store_true", help="keywords + VADER only")
    ap.add_argument("--out", type=Path, default=ROOT / "analysis" / "nlp_out")
    a = ap.parse_args()
    folders = session_folders(a.include, a.exclude)
    if not folders:
        sys.exit(f"no P## sessions with chat.jsonl in {SESSIONS}")
    print(f"sessions: {', '.join(p for p, _ in folders)}")
    df, eps = build_tables(folders)
    print(f"user messages: {len(df)}; failures: {len(eps)}")
    df = pd.concat([df, hand_features(df, frustrated_words())], axis=1)
    df["vader_compound"] = vader_scores(df.text.tolist())
    emb = None
    if not a.no_models:
        sc, emb = model_scores(df.text.tolist())
        if len(sc.columns):
            sc.index = df.index
            df = pd.concat([df, sc], axis=1)
    if "text_frus" in df:
        score, label, thr = "text_frus", "text frustration (pretrained models, 0-1)", 0.5
    else:
        df["vader_neg"] = (-df["vader_compound"].fillna(0) + 1) / 2
        score, label, thr = "vader_neg", "VADER negativity (0-1)", 0.6
    a.out.mkdir(parents=True, exist_ok=True)
    ep, epi = episode_level(df, eps, score, thr)
    pred, det = lopo_detection(df, emb, score)
    summary = {"participants": [p for p, _ in folders], "messages": int(len(df)), "score": score,
               "escalation": escalation(df, score), "repair_reaction": repair_reaction(df, score),
               "episodes": epi, "detection": det}
    df.drop(columns=["prev_text"]).to_csv(a.out / "messages.csv", index=False)
    ep.to_csv(a.out / "episodes.csv", index=False)
    pred.to_csv(a.out / "loo_predictions.csv", index=False)
    (a.out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    plot(df, ep, pred, score, a.out, label)
    report(summary, label, a.out)
    print((a.out / "nlp_report.md").read_text(encoding="utf-8"))
    print(f"\nwritten to {a.out}")


if __name__ == "__main__":
    main()
