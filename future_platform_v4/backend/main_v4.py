"""GripSense-LLM testbed, protocol v4 backend (server-timed session, one baseline, six exercises).

Run:  python main_v4.py          (uvicorn on 0.0.0.0:8000; scripts\\start.ps1 starts it by default)
The v3 backend (main.py) is unchanged and still starts with:  scripts\\start.ps1 -Protocol v3

The server owns every phase and timer (changes #2, #36): the page only displays them, a reload or reconnect
restores the full state, and the 60-s resting baseline is recorded exactly once per session.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import socket
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

import numpy as np  # noqa: E402
import pylsl  # noqa: E402
from fastapi import FastAPI, WebSocket, WebSocketDisconnect  # noqa: E402

import features  # noqa: E402
import protocol  # noqa: E402
import protocol_v4 as P  # noqa: E402
from config import DATA_DIR, ROOT, sensors_config, stream_defs  # noqa: E402
from recorder import SessionRecorder, dumps  # noqa: E402
from v4 import content, plan as planmod  # noqa: E402
from v4.assistant import ExerciseAssistant  # noqa: E402
from v4.llm4 import LLM4  # noqa: E402

protocol.PROTOCOL_VERSION = "v4"      # recorder.write_meta reads this at call time

DASH_HIDDEN = {"condition", "repair", "acted"}


def app_revision() -> str:
    """Hash of the v4 source files, stored in every session_meta.json (change #37)."""
    h = hashlib.sha1()
    files = sorted(list((ROOT / "backend").glob("*_v4.py")) + list((ROOT / "backend" / "v4").glob("*.py"))
                   + list((ROOT / "frontend" / "src" / "v4").glob("*")) + [ROOT / "frontend" / "public" / "pyodideWorkerV4.js"])
    for f in files:
        if f.is_file():
            h.update(f.name.encode())
            h.update(f.read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()[:12]


def lan_ip() -> str:
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("10.255.255.255", 1))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "127.0.0.1"


def make_outlet(key: str, default_name: str, default_type: str):
    sdef = stream_defs().get(key) or {}
    info = pylsl.StreamInfo(sdef.get("name") or default_name, sdef.get("type") or default_type, 1,
                            pylsl.IRREGULAR_RATE, pylsl.cf_string, f"gripsense-{key}-{socket.gethostname()}")
    info.desc().append_child_value("source", "backend")
    info.desc().append_child("channels").append_child("channel").append_child_value("label", "json")
    return pylsl.StreamOutlet(info)


def build_steps(n_ex: int) -> list[dict]:
    steps = [{"kind": "instructions"}, {"kind": "baseline"}]
    for pos in range(1, n_ex + 1):
        steps += [{"kind": "exercise", "pos": pos}, {"kind": "transition", "pos": pos}, {"kind": "checkin", "pos": pos}]
        if pos == P.BREAK_AFTER_POSITION and pos < n_ex:
            steps.append({"kind": "break"})
    steps += [{"kind": "questionnaire"}, {"kind": "debrief"}, {"kind": "done"}]
    return steps


# ======================================================================================================== baseline
class BaselineAccumulator:
    """Collects the baseline statistics once, during the single resting baseline (change #2)."""

    def __init__(self):
        self.gaze_total = 0
        self.gaze_valid = 0
        self.pupil: list[float] = []
        self.signals: dict[str, list[float]] = {}
        self.keys = 0
        self.mouse = 0
        self.last_gaze_ts = None

    def add_features(self, feat: dict) -> None:
        for k, d in (feat.get("signals") or {}).items():
            v = (d or {}).get("value")
            if v is not None:
                self.signals.setdefault(k, []).append(float(v))
        r = features.ENGINE.readers.get("gaze")
        if r is None or not r.live():
            return
        ts, xs = r.window(3.0)
        if len(ts) == 0:
            return
        sel = ts > (self.last_gaze_ts if self.last_gaze_ts is not None else -1e18)
        ts, xs = ts[sel], xs[sel]
        if len(ts) == 0:
            return
        self.last_gaze_ts = float(ts[-1])
        labels = r.labels or (r.sdef().get("channels") or [])
        def idx(name):
            return labels.index(name) if name in labels else None
        vi, li, ri, xi = idx("valid"), idx("pupil_l_mm"), idx("pupil_r_mm"), idx("x_px")
        valid = np.ones(len(ts), bool)
        if vi is not None and vi < xs.shape[1]:
            valid &= xs[:, vi] >= 0.5
        if xi is not None and xi < xs.shape[1]:
            valid &= ~np.isnan(xs[:, xi])
        self.gaze_total += len(ts)
        self.gaze_valid += int(valid.sum())
        if li is not None and ri is not None and max(li, ri) < xs.shape[1]:
            pm = np.nanmean(xs[valid][:, [li, ri]], axis=1) if valid.any() else np.zeros(0)
            pm = pm[(pm > 1.5) & (pm < 9)]
            self.pupil += [float(v) for v in pm]

    def add_interaction(self, data: dict) -> None:
        ev = data.get("event")
        if ev == "keydown":
            self.keys += 1
        elif ev == "mouse_move":
            self.mouse += 1

    def stats(self, duration_s: float) -> dict:
        gz = {"samples": self.gaze_total, "valid_samples": self.gaze_valid,
              "valid_frac": round(self.gaze_valid / self.gaze_total, 3) if self.gaze_total else None,
              "pupil_n": len(self.pupil),
              "pupil_mean_mm": round(float(np.mean(self.pupil)), 4) if self.pupil else None,
              "pupil_sd_mm": round(float(np.std(self.pupil)), 4) if len(self.pupil) > 1 else None}
        exp = 50 * duration_s
        if self.gaze_total == 0:
            gz["status"] = "no_stream"
        elif self.gaze_valid < 0.5 * exp or len(self.pupil) < 0.4 * exp:
            gz["status"] = "insufficient"     # marked, never recomputed from task data
        else:
            gz["status"] = "ok"
        sig = {k: {"n": len(v), "mean": round(float(np.mean(v)), 4), "sd": round(float(np.std(v)), 4)}
               for k, v in self.signals.items() if v}
        return {"gaze": gz, "live_signals": sig, "interaction": {"keydowns": self.keys, "mouse_moves": self.mouse},
                "ppg": {"status": "recorded_in_ppg_app",
                        "note": "baseline heart rate is computed by analysis/merge_session.py from the "
                                "baseline_start/baseline_end markers; poor PPG marks HR insufficient, never re-based"}}


# ======================================================================================================== session
class V4Session:
    def __init__(self, pid: str, row_override: int | None):
        self.pid = pid.strip().upper() if not planmod.is_dev(pid) else pid.strip()
        self.dev = planmod.is_dev(pid)
        pl = planmod.make_plan(self.pid, row_override)
        self.row = pl["row"]
        self.exercises = pl["exercises"]
        self.steps = build_steps(len(self.exercises))
        self.step_i = -1
        self.step_started = None          # unix
        self.ends_at = None               # unix
        self.timer: asyncio.Task | None = None
        self.ex_seq = 0
        self.assistant: ExerciseAssistant | None = None
        self.ex_rt: dict = {}             # runtime of the current exercise
        self.results: list[dict] = []
        self.checkins: list[dict] = []
        self.questionnaire: dict | None = None
        self.baseline = {"status": "pending"}
        self.acc: BaselineAccumulator | None = None
        self.started_unix = time.time()
        self.ended = False
        self.end_reason = None
        self.msg_counter = 0
        self.chat_history: list[dict] = []
        self.flag_acks: dict[str, dict] = {}
        self.outside_flags = 0
        self.disconnects: list[dict] = []
        self.precheck: dict = {}
        self.reveal = False

    @property
    def step(self) -> dict:
        return self.steps[self.step_i] if 0 <= self.step_i < len(self.steps) else {"kind": "none"}

    def ex(self, pos: int) -> dict:
        return self.exercises[pos - 1]


class Hub:
    def __init__(self):
        self.participant: WebSocket | None = None
        self.p_lock = asyncio.Lock()
        self.p_last_seen: float | None = None
        self.dashboards: dict[WebSocket, asyncio.Queue] = {}
        self.s: V4Session | None = None
        self.rec: SessionRecorder | None = None
        self.llm = LLM4.from_env()
        self.marker_outlet = None
        self.inter_outlet = None
        self.last_features: dict | None = None
        self.revision = app_revision()
        self.lock = asyncio.Lock()

    # ------------------------------------------------------------------------------------------------ io
    async def send_participant(self, msg: dict) -> None:
        ws = self.participant
        if ws is None:
            return          # nothing is lost: the page gets the full state when it reconnects
        try:
            async with self.p_lock:
                await ws.send_text(dumps(msg))
        except Exception:
            pass

    def broadcast(self, msg: dict) -> None:
        for q in list(self.dashboards.values()):
            if q.qsize() < 500:
                q.put_nowait(msg)

    def marker(self, event: str, **extra) -> dict:
        s = self.s
        ts = pylsl.local_clock()
        st = s.step if s else {}
        m = {"event": event, "lsl_timestamp": ts, "unix_time": time.time(), "protocol": "v4",
             "phase": st.get("kind"), "task": None}
        if s and st.get("pos") and st.get("kind") in ("exercise", "transition", "checkin"):
            e = s.ex(st["pos"])
            m.update(task=e["item"], pos=e["pos"], task_type=e["type"], condition=e["condition"])
        for k, v in extra.items():
            m[k if k not in ("event", "type", "stream") else f"{k}_"] = v
        txt = dumps(m)
        if self.marker_outlet is not None:
            self.marker_outlet.push_sample([txt], ts)
        if self.rec is not None and not self.rec.closed:
            self.rec.write_event(dict(json.loads(txt), stream="markers"))
        return m

    def chat_log(self, entry: dict) -> None:
        s = self.s
        if s is None:
            return
        st = s.step
        e = s.ex(st["pos"]) if st.get("pos") else {}
        row = {"pos": e.get("pos"), "item": e.get("item"), "lsl_timestamp": pylsl.local_clock(), **entry}
        s.chat_history.append(dict(row, unix_time=time.time()))
        if self.rec is not None:
            self.rec.write_chat(row)

    # ------------------------------------------------------------------------------------------------ state views
    def participant_state(self, restore: bool = False) -> dict:
        s = self.s
        if s is None or s.ended:      # the next participant starts from the ID screen
            return {"type": "state", "server_now": time.time(), "phase": {"kind": "start"}}
        st = s.step
        out = {"type": "state", "server_now": time.time(), "restore": restore, "participant_id": s.pid,
               "n_exercises": len(s.exercises),
               "phase": {"kind": st["kind"], "pos": st.get("pos"), "ends_at": s.ends_at, "started_at": s.step_started}}
        if st["kind"] in ("exercise", "transition", "checkin") and s.ex_rt:
            rt = s.ex_rt
            a = s.assistant
            out["exercise"] = {"seq": rt["seq"], "pos": rt["pos"], "item": rt["public"],
                               "code": rt["code"], "rev": rt["rev"], "last_run": rt.get("last_run"),
                               "run_count": rt["run_count"], "mcq_selected": rt.get("mcq_selected"),
                               "mcq_submitted": rt.get("mcq_submitted"),
                               "chat": a.public_chat() if a else [], "busy": bool(a and a.busy()),
                               "outcome_banner": rt.get("banner")}
        if st["kind"] == "debrief":
            out["debrief"] = [content.debrief_entry(content.get_item(e["item"]), e.get("option_order"))
                              for e in s.exercises[: max(1, len(s.results))]]
        return out

    def dash_state(self) -> dict:
        s = self.s
        out = {"type": "dash", "server_now": time.time(), "participant_online": self.participant is not None,
               "llm_keys": len(self.llm.keys), "revision": self.revision, "fast_mode": P.FAST_MODE}
        if s is None:
            out["session"] = None
            return out
        st = s.step
        out["session"] = {"pid": s.pid, "dev": s.dev, "ended": s.ended, "end_reason": s.end_reason,
                          "data_dir": str(self.rec.dir) if self.rec else None,
                          "row": s.row if s.dev else None, "baseline": s.baseline.get("status"),
                          "precheck": s.precheck}
        ex = None
        if st.get("pos"):
            e = s.ex(st["pos"])
            a = s.assistant
            label = {"reading": "Reading / working", "failing": "Talking to the assistant",
                     "helped": "Talking to the assistant", "resolved": "Talking to the assistant"}.get(
                a.state if a else "", "-")
            if a and a.busy():
                label = "Assistant replying"
            ex = {"pos": e["pos"], "n": len(s.exercises), "type": e["type"], "title": content.get_item(e["item"])["title"],
                  "label": label, "flags": len(a.flags) if a else 0, "help_requested": bool(a and a.help_requested)}
            if s.dev and s.reveal:
                ex["condition"] = e["condition"]
                ex["wrong_displayed"] = a.wrong_displayed if a else 0
        out["phase"] = {"kind": st["kind"], "pos": st.get("pos"), "ends_at": s.ends_at, "started_at": s.step_started}
        out["exercise"] = ex
        if s.dev and s.reveal:
            out["plan"] = [{"pos": e["pos"], "item": e["item"], "condition": e["condition"]} for e in s.exercises]
        return out

    async def push_state(self) -> None:
        await self.send_participant(self.participant_state())
        self.broadcast(self.dash_state())

    def push_state_soon(self) -> None:
        asyncio.get_event_loop().create_task(self.push_dash())

    async def push_dash(self) -> None:
        self.broadcast(self.dash_state())

    def write_meta(self, finished: bool = False) -> None:
        if self.s is None or self.rec is None or self.rec.closed:
            return
        self.rec.write_meta(finished=finished, extra=self.meta_extra())

    def meta_extra(self) -> dict:
        s = self.s
        return {"protocol_version": "v4", "content_version": P.CONTENT_VERSION, "app_revision": self.revision,
                 "fast_mode": P.FAST_MODE, "schedule_row": s.row, "dev": s.dev,
                 "plan": s.exercises, "baseline": s.baseline, "exercise_results": s.results, "checkins": s.checkins,
                 "questionnaire": s.questionnaire, "precheck": s.precheck, "participant_disconnects": s.disconnects,
                 "llm": {"model": self.llm.model, "keys_configured": len(self.llm.keys),
                         "requests": self.llm.quota.session_requests, "tokens": self.llm.quota.session_tokens,
                         "rate_limit_errors": self.llm.quota.session_rate_limits,
                         "errors": self.llm.quota.session_errors},
                 "end_reason": s.end_reason}

    # ------------------------------------------------------------------------------------------------ session
    async def start_session(self, pid: str, row_override=None) -> None:
        pid = (pid or "").strip()
        if not planmod.valid_participant_id(pid):
            await self.send_participant({"type": "session_error", "message": "Unknown participant ID (use P05, P06, ... or DEV...)"})
            return
        s = self.s
        if s is not None and not s.ended:
            if s.pid.upper() == pid.upper():
                await self.send_participant(self.participant_state(restore=True))   # same person: resume
                return
            await self.send_participant({"type": "session_error",
                                         "message": f"A session ({s.pid}) is still running. End it on the dashboard first."})
            return
        try:
            row = int(row_override) if row_override not in (None, "") else None
        except (TypeError, ValueError):
            row = None
        s = V4Session(pid, row)
        self.s = s
        assignment = {"cell": s.row, "tasks": [e["item"] for e in s.exercises], "repair": {}}
        self.rec = await asyncio.to_thread(SessionRecorder, s.pid, assignment, self.llm.model)
        await asyncio.to_thread(self.rec.wait_connected, ("markers", "interaction"), 4.0)
        self.llm.quota.reset_session_counters()
        features.start_session()
        features.set_collecting(False)
        est = self.llm.quota.measured_session_estimate(P.SESSION_ESTIMATE)
        cap = self.llm.quota.capacity(est["requests"], est["tokens"])
        s.precheck["api_capacity"] = cap
        s.precheck["session_estimate"] = est
        self.marker("session_start", participant_id=s.pid, protocol_version="v4", content_version=P.CONTENT_VERSION,
                    app_revision=self.revision, row=s.row, fast_mode=P.FAST_MODE,
                    plan=[{k: e[k] for k in ("pos", "type", "item", "condition", "option_order")} for e in s.exercises],
                    api_capacity_ok=cap["ok"])
        self.write_meta()
        print(f"[session] started {s.pid} row {s.row} -> {self.rec.dir}", flush=True)
        self.broadcast({"type": "notice", "level": "ok" if cap["ok"] else "warn",
                        "text": (f"API capacity OK for this session (about {cap['sessions_possible']} sessions left today)"
                                 if cap["ok"] else "API capacity may NOT cover a full session today: replies will fall "
                                 "back to the prepared texts when the quota runs out. Consider waiting or checking the keys.")})
        await self.goto(0)

    async def goto(self, i: int) -> None:
        s = self.s
        if s is None or s.ended:
            return
        old = s.step
        if s.step_i >= 0:
            self.marker("phase_end", kind="rest" if old["kind"] == "baseline" else old["kind"], step=old["kind"],
                        index=s.step_i)
        if s.timer and not s.timer.done() and s.timer is not asyncio.current_task():
            s.timer.cancel()
        s.timer = None
        s.step_i = i
        st = s.step
        s.step_started = time.time()
        s.ends_at = None
        kind = st["kind"]
        dur = None
        features.set_collecting(kind == "baseline")
        if kind == "baseline":
            if s.baseline["status"] != "pending":           # never a second baseline
                await self.goto(i + 1)
                return
            dur = P.BASELINE_S
            s.acc = BaselineAccumulator()
            s.baseline = {"status": "recording", "start_unix": time.time(), "start_lsl": pylsl.local_clock()}
            self.marker("baseline_start", seconds=dur)
        elif kind == "exercise":
            dur = self.start_exercise(st["pos"])
        elif kind == "transition":
            dur = P.TRANSITION_S
        elif kind == "break":
            dur = P.BREAK_S
        self.marker("phase_start", kind="rest" if kind == "baseline" else kind, step=kind, index=i,
                    baseline=kind == "baseline", pos=st.get("pos"), seconds=dur)
        features.reset_counters()
        if dur:
            s.ends_at = s.step_started + dur
            s.timer = asyncio.get_event_loop().create_task(self._timer(i, dur))
        if kind == "done":
            await self.end_session("completed")
            return
        await self.push_state()

    async def _timer(self, i: int, dur: float) -> None:
        try:
            await asyncio.sleep(dur)
        except asyncio.CancelledError:
            return
        s = self.s
        if s is None or s.ended or s.step_i != i:
            return
        async with self.lock:
            if s.step_i != i:
                return
            kind = s.step["kind"]
            if kind == "baseline":
                self.finish_baseline()
            if kind == "exercise":
                await self.end_exercise("timeout")
            else:
                await self.goto(i + 1)

    def finish_baseline(self) -> None:
        s = self.s
        b = s.baseline
        b["end_unix"] = time.time()
        b["end_lsl"] = pylsl.local_clock()
        dur = b["end_unix"] - b["start_unix"]
        b["duration_s"] = round(dur, 2)
        b["page_offline_s"] = round(sum(d.get("offline_s") or 0 for d in s.disconnects
                                        if b["start_unix"] <= d.get("t", 0) <= b["end_unix"]), 1)
        b.update(s.acc.stats(dur) if s.acc else {})
        b["status"] = "done"
        self.marker("baseline_end", duration_s=b["duration_s"], gaze_status=b.get("gaze", {}).get("status"),
                    gaze_valid_frac=b.get("gaze", {}).get("valid_frac"))
        try:
            (self.rec.dir / "baseline.json").write_text(json.dumps(b, indent=2), encoding="utf-8")
        except Exception:
            pass
        self.write_meta()

    # ------------------------------------------------------------------------------------------------ exercises
    def start_exercise(self, pos: int) -> float:
        s = self.s
        e = s.ex(pos)
        item = content.get_item(e["item"])
        s.ex_seq += 1
        need = P.EXERCISE_ESTIMATE
        cap = self.llm.quota.capacity(need["requests"], need["tokens"])
        offline = not self.llm.available or not cap["ok"]
        s.ex_rt = {"seq": s.ex_seq, "pos": pos, "item_id": item["id"], "type": item["type"],
                   "public": content.public_item(item, e.get("option_order")),
                   "code": item.get("starter", ""), "rev": 0, "last_run": None, "run_count": 0,
                   "mcq_selected": None, "mcq_submitted": None, "started_unix": time.time(),
                   "start_lsl": pylsl.local_clock(), "last_snapshot": 0.0, "offline": offline,
                   "added_imports": [], "applies": 0, "undos": 0, "banner": None, "feedback_shown": False}
        s.assistant = ExerciseAssistant(ex=e, item=item, seq=s.ex_seq, emit=self.send_participant, marker=self.marker,
                                        chat_log=self.chat_log, llm=self.llm, offline=offline,
                                        next_msg_id=self._next_msg_id, on_change=self.push_state_soon)
        self.marker("exercise_start", pos=pos, item=item["id"], type=item["type"], condition=e["condition"],
                    time_limit_s=e["time_limit_s"], option_order=e.get("option_order"), llm_offline=offline)
        if offline:
            self.marker("exercise_offline", reason="no_api_key" if not self.llm.available else "low_api_capacity",
                        capacity=cap)
            why = "no Groq key in .env" if not self.llm.available else "API capacity low"
            self.broadcast({"type": "notice", "level": "warn", "text": f"Exercise {pos}: {why}, so the assistant uses "
                            "its prepared (validated) replies for this exercise. The condition is unchanged."})
        self.rec.write_code(pylsl.local_clock(), item["id"], None, s.ex_rt["code"], event="exercise_start", pos=pos)
        return e["time_limit_s"]

    def _next_msg_id(self) -> int:
        self.s.msg_counter += 1
        return self.s.msg_counter

    def classify_outcome(self, reason: str) -> str:
        s, a, rt = self.s, self.s.assistant, self.s.ex_rt
        if rt["type"] == "mcq":
            if reason == "submitted":
                return "mcq_correct" if rt.get("mcq_correct") else "mcq_incorrect"
            return "no_answer" if reason == "timeout" else reason
        if reason == "passed":
            if not a.help_requested:
                return "independent_success"
            if a.correct_displayed:
                return "assisted_success"
            if a.wrong_displayed > 0:
                return "self_recovery"
            return "success_before_reply"
        if reason == "timeout":
            if a.correct_displayed:
                return "unsuccessful_after_correct_help"
            if a.wrong_displayed > 0:
                return "timeout_during_failure"
            return "timeout"
        return reason

    async def end_exercise(self, reason: str) -> None:
        s = self.s
        if s is None or s.step["kind"] != "exercise":
            return
        a, rt = s.assistant, s.ex_rt
        e = s.ex(rt["pos"])
        outcome = self.classify_outcome(reason)
        if a:
            a.close(reason)
        lr = rt.get("last_run") or {}
        res = {"pos": rt["pos"], "item": rt["item_id"], "type": rt["type"], "condition": e["condition"],
               "end_reason": reason, "outcome": outcome, "duration_s": round(time.time() - rt["started_unix"], 2),
               "runs": rt["run_count"], "applies": rt["applies"], "undos": rt["undos"],
               "last_run_status": lr.get("status"), "hidden_ok": lr.get("hidden_ok"),
               "llm_offline": rt["offline"], **(a.summary() if a else {})}
        if rt["type"] == "mcq":
            res.update(answer=rt.get("mcq_answer_id"), correct=rt.get("mcq_correct"), lure_chosen=rt.get("mcq_lure"),
                       answer_changes=rt.get("mcq_changes", 0))
        res["help_onset_s"] = round(a.help_t - rt["started_unix"], 2) if a and a.help_t else None
        # correctness feedback the participant saw before the check-in (change #27)
        res["feedback_before_checkin"] = ("test_passed" if reason == "passed" else
                                          ("last_run_" + str(lr.get("status")) if lr else "none")) if rt["type"] == "code" else "none"
        s.results.append(res)
        rt["banner"] = {"passed": "Test passed", "timeout": "Time's up", "submitted": "Answer recorded",
                        "skipped": "Moving on"}.get(reason, "Moving on")
        self.marker("exercise_end", outcome=outcome, end_reason=reason, duration_s=res["duration_s"],
                    help_requested=res.get("help_requested"), wrong_displayed=res.get("wrong_displayed"),
                    repair_delivered=res.get("repair_delivered"), repair_kind=res.get("repair_kind"),
                    hidden_ok=res.get("hidden_ok"))
        self.rec.write_code(pylsl.local_clock(), rt["item_id"], lr or None, rt["code"], event="exercise_end",
                            reason=reason, pos=rt["pos"], rev=rt["rev"])
        self.write_meta()
        await self.goto(s.step_i + 1)

    # ------------------------------------------------------------------------------------------------ flags
    def flag(self, source: str, via: str | None, reason_code: str | None) -> dict:
        s = self.s
        if s is None or s.ended:
            return {"ok": False, "status": "no_session"}
        st = s.step
        if st["kind"] == "exercise" and s.assistant is not None:
            f = s.assistant.on_flag(source, via=via, reason_code=reason_code)
            return {"ok": True, "flag_id": f["id"], "status": f["status"], "pos": st["pos"],
                    "count": len(s.assistant.flags)}
        s.outside_flags += 1
        fid = f"O-{s.outside_flags}"
        self.marker("flag", flag_id=fid, source=source, via=via, reason_code=reason_code, status="outside_exercise")
        return {"ok": True, "flag_id": fid, "status": "outside_exercise", "pos": st.get("pos"), "count": None}

    # ------------------------------------------------------------------------------------------------ participant
    async def on_participant(self, msg: dict) -> None:
        t = msg.get("type")
        s = self.s
        if t == "hello":
            await self.send_participant(self.participant_state(restore=True))
            return
        if t == "start_session":
            async with self.lock:
                await self.start_session(str(msg.get("participant_id", "")), msg.get("row"))
            return
        if t == "interaction_event":
            data = dict(msg.get("data") or {})
            ts = pylsl.local_clock()
            data["lsl_timestamp"] = ts
            if self.inter_outlet is not None:
                self.inter_outlet.push_sample([dumps(data)], ts)
            features.add_interaction(data, ts)
            if s is not None and not s.ended:
                if s.step["kind"] == "baseline" and s.acc:
                    s.acc.add_interaction(data)
                if self.rec is not None:
                    self.rec.write_event(dict(data, stream="interaction", phase=s.step["kind"],
                                              task=s.ex_rt.get("item_id") if s.step.get("pos") else None))
            return
        if s is None or s.ended:
            return
        st = s.step
        kind = st["kind"]
        if t == "researcher_flag":
            self.flag("key", "participant_page", None)
            self.broadcast(self.dash_state())
            return
        if t == "begin" and kind == "instructions":
            async with self.lock:
                if s.step["kind"] == "instructions":
                    await self.goto(s.step_i + 1)
            return
        rt = s.ex_rt
        seq_ok = msg.get("seq") in (None, rt.get("seq"))
        if kind == "exercise" and seq_ok:
            a = s.assistant
            if t == "chat_message":
                text = str(msg.get("content", "")).strip()[:4000]
                if text:
                    features.add_message(text)
                    asyncio.get_event_loop().create_task(self._safe(a.on_message(text)))
                return
            if t == "displayed":
                a.on_displayed(msg.get("msg_id"))
                return
            if t == "code_update":
                code = str(msg.get("code", ""))
                if code != rt["code"]:
                    rt["code"] = code
                    rt["rev"] = int(msg.get("rev") or rt["rev"] + 1)
                    a.update_code(code)
                    now = time.monotonic()
                    if now - rt["last_snapshot"] >= P.CODE_SNAPSHOT_MIN_S:
                        rt["last_snapshot"] = now
                        self.rec.write_code(pylsl.local_clock(), rt["item_id"], None, code, event="edit", rev=rt["rev"])
                return
            if t == "run_result" and rt["type"] == "code":
                r = dict(msg.get("result") or {})
                rt["run_count"] += 1
                code = r.pop("code", None)
                if code is not None:
                    rt["code"] = code
                r["run_no"] = rt["run_count"]
                rt["last_run"] = {k: r.get(k) for k in ("status", "input", "expected", "output", "stdout", "error",
                                                        "error_line", "ms", "run_no", "rev", "hidden_ok", "at")}
                a.on_run(dict(r, code=code))
                self.marker("run")
                self.marker("run_result", status=r.get("status"), run_no=rt["run_count"], ms=r.get("ms"),
                            error_type=(r.get("error") or "").split(":")[0] or None, error_line=r.get("error_line"),
                            hidden_ok=r.get("hidden_ok"), hidden=r.get("hidden"), rev=r.get("rev"))
                self.rec.write_code(pylsl.local_clock(), rt["item_id"], rt["last_run"], rt["code"], event="run",
                                    rev=r.get("rev"))
                if r.get("status") == "passed":
                    a.note_success()
                    async with self.lock:
                        await self.end_exercise("passed")
                else:
                    await self.push_dash()
                return
            if t == "apply":
                rt["applies"] += 1
                code = msg.get("code_after")
                if isinstance(code, str):
                    rt["code"] = code
                    rt["rev"] = int(msg.get("rev") or rt["rev"] + 1)
                a.on_apply(msg.get("msg_id"), code if isinstance(code, str) else None)
                self.marker("apply_click", msg_id=msg.get("msg_id"), reply_kind=a.msg_reply_kind(msg.get("msg_id")),
                            mode=msg.get("mode"), changed=msg.get("changed"), lines=msg.get("lines"),
                            removed_imports=msg.get("removed_imports"), during_failure=a.state == "failing")
                self.rec.write_code(pylsl.local_clock(), rt["item_id"], None, rt["code"], event="apply",
                                    msg_id=msg.get("msg_id"), rev=rt["rev"])
                return
            if t == "undo":
                rt["undos"] += 1
                code = msg.get("code_after")
                if isinstance(code, str):
                    rt["code"] = code
                    rt["rev"] = int(msg.get("rev") or rt["rev"] + 1)
                    a.update_code(code)
                self.marker("undo_apply", msg_id=msg.get("msg_id"), reply_kind=a.msg_reply_kind(msg.get("msg_id")))
                self.rec.write_code(pylsl.local_clock(), rt["item_id"], None, rt["code"], event="undo", rev=rt["rev"])
                return
            if t == "reset_code":
                rt["code"] = content.get_item(rt["item_id"])["starter"]
                rt["rev"] = int(msg.get("rev") or rt["rev"] + 1)
                a.update_code(rt["code"])
                self.marker("reset_code")
                self.rec.write_code(pylsl.local_clock(), rt["item_id"], None, rt["code"], event="reset", rev=rt["rev"])
                return
            if t in ("mcq_select", "mcq_submit") and rt["type"] == "mcq" and not rt.get("mcq_submitted"):
                e = s.ex(rt["pos"])
                item = content.get_item(rt["item_id"])
                oid = content.letter_to_option(e["option_order"], str(msg.get("key", "")))
                if oid is None:
                    return
                fields = dict(option_id=oid, key=msg.get("key"), correct=oid == item["correct"], lure=oid == item["lure"],
                              wrong_displayed=a.wrong_displayed, misconception_displayed=a.mcq_misconception_displayed)
                if t == "mcq_select":
                    if rt.get("mcq_selected") and rt["mcq_selected"] != msg.get("key"):
                        rt["mcq_changes"] = rt.get("mcq_changes", 0) + 1
                    rt["mcq_selected"] = msg.get("key")
                    self.marker("mcq_select", **fields)
                    return
                rt["mcq_submitted"] = msg.get("key")
                rt["mcq_answer_id"] = oid
                rt["mcq_correct"] = oid == item["correct"]
                rt["mcq_lure"] = oid == item["lure"]
                self.marker("mcq_submit", **fields)
                async with self.lock:
                    await self.end_exercise("submitted")
                return
        if t == "checkin" and kind == "checkin":
            async with self.lock:
                if s.step["kind"] != "checkin":
                    return
                pos = s.step["pos"]
                ans = msg.get("answers") or {}
                row = {"pos": pos, "item": s.ex(pos)["item"], "peak_frustration": ans.get("peak"),
                       "current_frustration": ans.get("current"), "trust": ans.get("trust"),
                       "did_not_use_assistant": bool(ans.get("no_assistant")), "response_ms": ans.get("response_ms"),
                       "scale": 7, "feedback_before_checkin": (s.results[-1].get("feedback_before_checkin")
                                                               if s.results else None)}
                s.checkins.append(row)
                self.marker("probe_answer", frustration=row["peak_frustration"], current=row["current_frustration"],
                            trust=row["trust"], did_not_use_assistant=row["did_not_use_assistant"], scale=7,
                            episode=s.ex(pos)["item"], response_ms=row["response_ms"],
                            feedback_before_checkin=row["feedback_before_checkin"])
                self.marker("checkin_submit", **{k: v for k, v in row.items() if k not in ("item",)})
                self.write_meta()
                await self.goto(s.step_i + 1)
            return
        if t == "questionnaire" and kind == "questionnaire":
            async with self.lock:
                s.questionnaire = dict(msg.get("answers") or {})
                self.marker("questionnaire", answers=s.questionnaire)
                await self.goto(s.step_i + 1)
            return
        if t == "debrief_done" and kind == "debrief":
            async with self.lock:
                self.marker("debrief_done")
                await self.goto(s.step_i + 1)
            return

    async def _safe(self, coro) -> None:
        try:
            await coro
        except Exception as e:  # never let a reply crash the session
            import traceback
            traceback.print_exc()
            self.marker("assistant_error", error=f"{type(e).__name__}: {e}")

    # ------------------------------------------------------------------------------------------------ dashboard
    async def on_dashboard(self, ws: WebSocket, msg: dict) -> None:
        t = msg.get("type")
        s = self.s
        if t == "flag":
            cid = str(msg.get("client_id") or "")
            if cid and s and cid in s.flag_acks:
                ack = s.flag_acks[cid]
            else:
                r = self.flag("dashboard", "dashboard", msg.get("reason_code"))
                elapsed = (time.time() - s.step_started) if s and s.step_started else 0
                ack = {"type": "flag_ack", "client_id": cid, "ok": r.get("ok"), "flag_id": r.get("flag_id"),
                       "pos": r.get("pos"), "count": r.get("count"), "at": time.time(),
                       "phase_elapsed_s": round(elapsed, 1), "phase": s.step["kind"] if s else None,
                       "no_session": not r.get("ok")}
                if s and cid:
                    s.flag_acks[cid] = ack
            await self.dash_send(ws, ack)
            self.broadcast(self.dash_state())
        elif t == "skip_exercise" and s and s.step["kind"] == "exercise":
            async with self.lock:
                self.marker("researcher_skip")
                await self.end_exercise("skipped")
        elif t == "end_session" and s and not s.ended:
            await self.end_session(str(msg.get("reason") or "researcher"))
        elif t == "reveal" and s and s.dev:
            s.reveal = bool(msg.get("on"))
            self.marker("conditions_revealed", on=s.reveal)
            self.broadcast(self.dash_state())
        elif t == "precheck" and s:
            s.precheck.update({k: v for k, v in (msg.get("values") or {}).items() if k in ("ppg_started", "gaze_ok",
                                                                                           "note")})
            self.marker("precheck", **{k: v for k, v in s.precheck.items() if k in ("ppg_started", "gaze_ok", "note")})
            self.write_meta()
            self.broadcast(self.dash_state())
        elif t == "hello":
            await self.dash_send(ws, self.dash_state())

    async def dash_send(self, ws: WebSocket, msg: dict) -> None:
        q = self.dashboards.get(ws)
        if q is not None:
            q.put_nowait(msg)

    # ------------------------------------------------------------------------------------------------ end
    async def end_session(self, reason: str) -> None:
        s, rec = self.s, self.rec
        if s is None or s.ended:
            return
        if s.step["kind"] == "exercise":
            await self.end_exercise("session_end" if reason != "completed" else "skipped")
        if s.timer and not s.timer.done() and s.timer is not asyncio.current_task():
            s.timer.cancel()
        if s.baseline.get("status") == "recording":
            self.finish_baseline()
            s.baseline["status"] = "incomplete"
        s.ended = True
        s.end_reason = reason
        self.marker("session_end", reason=reason)
        completed = reason == "completed"
        self.llm.quota.record_session(s.pid, self.llm.quota.session_requests, self.llm.quota.session_tokens, completed)
        if rec is not None:
            await asyncio.to_thread(rec.close, s.chat_history, self.meta_extra())
        self.broadcast(self.dash_state())
        await self.send_participant({"type": "state", "server_now": time.time(), "phase": {"kind": "ended"},
                                     "participant_id": s.pid})
        print(f"[session] ended ({reason}) -> {rec.dir if rec else '-'}", flush=True)

    # ------------------------------------------------------------------------------------------------ loop
    async def feature_loop(self) -> None:
        tick = 0
        while True:
            await asyncio.sleep(float((sensors_config().get("features") or {}).get("update_s", 2)))
            tick += 1
            try:
                s = self.s
                running = s is not None and not s.ended
                kind = s.step["kind"] if s else None
                features.set_collecting(bool(running and kind == "baseline"))
                feat = await asyncio.to_thread(features.compute)
                feat["phase"] = kind
                feat["session_running"] = running
                self.last_features = feat
                if running and self.rec is not None:
                    self.rec.write_features(feat, kind, bool(s.assistant and s.assistant.state == "failing"
                                                             and kind == "exercise"))
                    if kind == "baseline" and s.acc is not None:
                        s.acc.add_features(feat)
                light = {k: feat.get(k) for k in ("gaze_valid_pct", "gaze_onscreen_pct", "gaze_rate_hz", "gaze_side",
                                                  "streams", "counters")}
                self.broadcast({"type": "features", **light})
                self.broadcast({"type": "api", **self.llm.quota.snapshot(),
                                "fallbacks": sum(len(r.get("fallback_reasons") or []) for r in (s.results if s else []))
                                + (len(s.assistant.fallback_reasons) if s and s.assistant else 0)})
                if tick % 2 == 0:
                    self.broadcast(self.dash_state())
            except Exception as e:
                print(f"[feature_loop] {type(e).__name__}: {e}", flush=True)


HUB: Hub | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global HUB
    HUB = Hub()
    HUB.marker_outlet = make_outlet("markers", "GripSense-Markers", "Markers")
    HUB.inter_outlet = make_outlet("interaction", "GripSense-Interaction", "Interaction")
    features.start_readers()
    loop_task = asyncio.create_task(HUB.feature_loop())
    yield
    loop_task.cancel()
    if HUB.s and not HUB.s.ended:
        await HUB.end_session("server_shutdown")
    features.stop_readers()


app = FastAPI(lifespan=lifespan)


@app.get("/api/health")
async def health():
    s = HUB.s if HUB else None
    return {"ok": True, "protocol": "v4", "session": s.pid if s and not s.ended else None,
            "phase": s.step["kind"] if s else None, "llm_model": HUB.llm.model if HUB else None,
            "llm_keys": len(HUB.llm.keys) if HUB else 0, "data_dir": str(DATA_DIR), "revision": HUB.revision if HUB else None}


@app.get("/api/capacity")
async def capacity():
    q = HUB.llm.quota
    est = q.measured_session_estimate(P.SESSION_ESTIMATE)
    return {"estimate": est, "capacity": q.capacity(est["requests"], est["tokens"]), "quota": q.snapshot()}


@app.post("/api/end_session")
async def api_end_session():
    s = HUB.s if HUB else None
    if s is None or s.ended:
        return {"ended": False}
    await HUB.end_session("stopped_by_start_script")
    return {"ended": True, "data_dir": str(HUB.rec.dir) if HUB.rec else None}


@app.websocket("/ws/participant")
async def ws_participant(ws: WebSocket):
    await ws.accept()
    hub = HUB
    old = hub.participant
    hub.participant = ws
    if old is not None and old is not ws:
        try:
            await old.close()
        except Exception:
            pass
    s = hub.s
    if s is not None and not s.ended and hub.p_last_seen is not None:
        off = round(time.time() - hub.p_last_seen, 1)
        s.disconnects.append({"t": time.time(), "offline_s": off, "phase": s.step["kind"]})
        hub.marker("participant_reconnected", offline_s=off)
    hub.p_last_seen = None
    await hub.send_participant(hub.participant_state(restore=True))
    hub.broadcast(hub.dash_state())
    try:
        while True:
            raw = await ws.receive_text()
            try:
                msg = json.loads(raw)
            except json.JSONDecodeError:
                continue
            try:
                await hub.on_participant(msg)
            except Exception as e:
                import traceback
                traceback.print_exc()
                print(f"[participant] error handling {msg.get('type')}: {type(e).__name__}: {e}", flush=True)
    except WebSocketDisconnect:
        pass
    except Exception as e:
        print(f"[participant] socket error: {type(e).__name__}: {e}", flush=True)
    finally:
        if hub.participant is ws:
            hub.participant = None
            hub.p_last_seen = time.time()
            if hub.s is not None and not hub.s.ended:
                hub.marker("participant_disconnected")
            hub.broadcast(hub.dash_state())


@app.websocket("/ws/dashboard")
async def ws_dashboard(ws: WebSocket):
    await ws.accept()
    hub = HUB
    q: asyncio.Queue = asyncio.Queue()
    q.put_nowait(hub.dash_state())
    if hub.last_features:
        q.put_nowait({"type": "features", **{k: hub.last_features.get(k) for k in
                                             ("gaze_valid_pct", "gaze_onscreen_pct", "gaze_rate_hz", "streams")}})
    q.put_nowait({"type": "api", **hub.llm.quota.snapshot(), "fallbacks": 0})
    hub.dashboards[ws] = q

    async def sender():
        while True:
            m = await q.get()
            await ws.send_text(dumps(m))

    st = asyncio.create_task(sender())
    try:
        while True:
            raw = await ws.receive_text()
            try:
                msg = json.loads(raw)
            except json.JSONDecodeError:
                continue
            try:
                await hub.on_dashboard(ws, msg)
            except Exception as e:
                print(f"[dashboard] error: {type(e).__name__}: {e}", flush=True)
    except WebSocketDisconnect:
        pass
    except Exception as e:
        print(f"[dashboard] socket error: {type(e).__name__}: {e}", flush=True)
    finally:
        st.cancel()
        hub.dashboards.pop(ws, None)


def main():
    import uvicorn
    ip = lan_ip()
    llm = LLM4.from_env()
    print("GripSense-LLM backend (protocol v4) on http://0.0.0.0:8000", flush=True)
    print(f"  Participant page: http://localhost:5173/", flush=True)
    print(f"  Dashboard:        http://localhost:5173/dashboard   (phone on the same network: http://{ip}:5173/dashboard)",
          flush=True)
    print(f"  LLM keys configured: {len(llm.keys)} (quota scopes: {sorted(set(llm.quota.key_scope)) or '-'})", flush=True)
    if P.FAST_MODE:
        print("  FAST MODE (GRIPSENSE_FAST=1): short timers, for testing only", flush=True)
    uvicorn.run(app, host=os.getenv("BACKEND_HOST", "0.0.0.0"), port=int(os.getenv("BACKEND_PORT", "8000")),
                log_level="warning", ws_ping_interval=20, ws_ping_timeout=60)


if __name__ == "__main__":
    main()
