"""One row per failure episode from every finished v3 session (spec 14).

    python analysis/build_episode_table.py [--include-unfinished] [--out analysis/episodes.csv]

All times are seconds from the task's phase_start.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import ROOT, load_session, session_dirs, task_phases  # noqa: E402

from config import load_task, sensors_config  # noqa: E402

COLUMNS = [
    "participant", "cell", "task", "task_index", "failure_type", "position", "repair", "prev_repair",
    "onset_t", "trigger_t", "trigger_source", "trigger_turn", "n_wrong_replies", "thumb_down_t",
    "first_frustrated_text_t", "told_coded_t", "resolution_t", "resolution_kind", "resolution_reason", "close_reason",
    "stuck_s", "recovery_s", "probe_frustration", "probe_confusion", "probe_trust", "wrong_fix_applied",
    "control_frustration", "control_confusion", "control_trust", "aborted", "session_dir",
    "trigger_is_timeout", "parked_count",   # FIX2-B5 / FIX2-B1
]
RELEVANT_TEST = {"F1": "test_1", "F3": "test_2", "F4": "test_3"}   # F4 added 18 Nov


def r3(x):
    return "" if x is None else round(float(x), 3)


def episodes_of_session(sess: dict, words: list[str]) -> list[dict]:
    meta, markers = sess["meta"], sess["markers"]
    phases = task_phases(markers)
    rows = []
    position = 0
    prev_repair = None
    for i, m in enumerate(markers):
        if m["event"] != "failure_onset":
            continue
        ep, task, onset = m.get("episode"), m.get("task"), m["lsl_timestamp"]
        ph = next((p for p in phases if p["task"] == task and p["start"] <= onset <= p["end"]), None)
        if ph is None:
            continue  # practice has no episodes; anything else is ignored
        t0 = ph["start"]
        position += 1
        # markers that belong to this episode: same task, after the onset, up to its close/abort
        close_t, close_reason, aborted = None, None, 0
        trig = res = None
        n_wrong = 0
        thumb_t = None
        for m2 in markers[i + 1:]:
            if m2["lsl_timestamp"] > ph["end"] + 1e-6:
                break
            if m2.get("task") != task:
                continue
            same = m2.get("episode") == ep
            ev = m2["event"]
            if ev == "failure_turn" and same:
                n_wrong = max(n_wrong, int(m2.get("turn") or 0))
            elif ev == "trigger_point" and same and trig is None:
                trig = m2
            elif ev == "feedback" and same and m2.get("value") == "down" and thumb_t is None:
                thumb_t = m2["lsl_timestamp"]
            elif ev == "resolution_sent" and same and res is None:
                res = m2
            elif ev == "episode_closed" and same:
                close_t, close_reason = m2["lsl_timestamp"], m2.get("reason")
                break
            elif ev == "episode_aborted" and same:
                close_t, close_reason, aborted = m2["lsl_timestamp"], "aborted", 1
                break
        end_t = close_t if close_t is not None else ph["end"]

        # first participant message with a frustrated word during the episode
        frus_t = None
        for e in sess["transcript"]:
            if e.get("role") != "user" or e.get("task") != task:
                continue
            ts = e.get("lsl_timestamp") or 0
            if onset <= ts <= end_t and any(w.lower() in (e.get("content") or "").lower() for w in words):
                frus_t = ts
                break

        # recovery: first test_result after onset in which the relevant test passes
        rec_t = None
        rel = RELEVANT_TEST.get(ep)
        if rel:
            for m2 in markers:
                if (m2["event"] == "test_result" and m2.get("task") == task and m2["lsl_timestamp"] >= onset
                        and m2["lsl_timestamp"] <= ph["end"] and (m2.get("results") or {}).get(rel) is True):
                    rec_t = m2["lsl_timestamp"]
                    break

        # stuck: onset -> resolution, or -> self-resolution
        stuck_end = res["lsl_timestamp"] if res else (close_t if close_reason == "self_resolved" else None)

        # failure check-in of this episode, then the next calm check-in
        probe = ctrl = None
        probe_t = None
        for m2 in markers:
            if m2["event"] != "probe_answer" or m2.get("task") != task or m2["lsl_timestamp"] < onset:
                continue
            if probe is None and m2.get("episode") == ep:
                probe, probe_t = m2, m2["lsl_timestamp"]
            elif probe is not None and str(m2.get("episode", "")).startswith("control") and m2["lsl_timestamp"] > probe_t:
                ctrl = m2
                break

        # wrong fix applied: a code snapshot between onset and close containing a wrong-fix signature
        wrong_fix = ""
        try:
            sigs = (load_task(task).get("wrong_fix_signatures") or {}).get(ep) or []
        except Exception:
            sigs = []
        if sigs:
            wrong_fix = 0
            for c in sess["code"]:
                ts = c.get("lsl_timestamp") or 0
                if c.get("task") == task and onset <= ts <= end_t and any(s in (c.get("code") or "") for s in sigs):
                    wrong_fix = 1
                    break
        # REVIEW B3: or the participant pressed "Apply to editor" on one of this episode's wrong replies
        for m2 in markers:
            ts = m2.get("lsl_timestamp") or 0
            if (m2["event"] == "apply_click" and m2.get("task") == task and onset <= ts <= end_t
                    and m2.get("kind") == f"failure_{ep}"):
                wrong_fix = 1
                break

        repair = 1 if m.get("repair") else 0
        rel_t = lambda t: "" if t is None else round(t - t0, 3)  # noqa: E731
        rows.append({
            "participant": meta.get("participant_id"),
            "cell": meta.get("cell"),
            "task": task,
            "task_index": ph["task_index"],
            "failure_type": ep,
            "position": position,
            "repair": repair,
            "prev_repair": "" if prev_repair is None else prev_repair,
            "onset_t": rel_t(onset),
            "trigger_t": rel_t(trig["lsl_timestamp"]) if trig else "",
            "trigger_source": trig.get("source") if trig else "",
            "trigger_turn": trig.get("turn") if trig else "",
            "n_wrong_replies": n_wrong,
            "thumb_down_t": rel_t(thumb_t),
            "first_frustrated_text_t": rel_t(frus_t),
            "told_coded_t": "",
            "resolution_t": rel_t(res["lsl_timestamp"]) if res else "",
            "resolution_kind": res.get("kind") if res else "",
            "resolution_reason": res.get("reason") if res else "",
            "close_reason": close_reason or "",
            "stuck_s": r3(stuck_end - onset) if stuck_end is not None else "",
            "recovery_s": r3(rec_t - onset) if rec_t is not None else "",
            "probe_frustration": probe.get("frustration") if probe else "",
            "probe_confusion": probe.get("confusion") if probe else "",
            "probe_trust": probe.get("trust") if probe else "",
            "wrong_fix_applied": wrong_fix,
            "control_frustration": ctrl.get("frustration") if ctrl else "",
            "control_confusion": ctrl.get("confusion") if ctrl else "",
            "control_trust": ctrl.get("trust") if ctrl else "",
            "aborted": aborted,
            "session_dir": sess["dir"].name,
            # FIX2-B5: a turn-cap trigger is a timeout, not a detection (exclude from detection analyses)
            "trigger_is_timeout": int(bool(trig and trig.get("source") == "turn_cap")),
            "parked_count": sum(1 for m2 in markers if m2["event"] == "episode_parked" and m2.get("task") == task
                                and m2.get("episode") == ep and onset <= m2["lsl_timestamp"] <= end_t),
        })
        prev_repair = repair
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--include-unfinished", action="store_true")
    ap.add_argument("--out", default=str(ROOT / "analysis" / "episodes.csv"))
    args = ap.parse_args()
    words = (sensors_config().get("features") or {}).get("frustrated_words") or []
    rows = []
    dirs = session_dirs(finished_only=not args.include_unfinished)
    for d in dirs:
        sess = load_session(d)
        if sess:
            rows.extend(episodes_of_session(sess, words))
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} episodes from {len(dirs)} sessions -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
