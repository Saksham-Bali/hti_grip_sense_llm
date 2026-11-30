"""GripSense-LLM testbed backend: WebSockets, LSL outlets, markers, feature loop (spec 6.2).

Run:  python main.py      (uvicorn on 0.0.0.0:8000)
"""
from __future__ import annotations

import asyncio
import json
import os
import socket
import sys
import time
from collections import deque
from contextlib import asynccontextmanager
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
try:  # Windows consoles/log files are not UTF-8 by default
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

import pylsl  # noqa: E402
from fastapi import FastAPI, WebSocket, WebSocketDisconnect  # noqa: E402

import features  # noqa: E402
import protocol  # noqa: E402
from config import DATA_DIR, load_assignment, load_task, public, sensors_config, stream_defs  # noqa: E402
from llm import LLMClient  # noqa: E402
from orchestrator import Orchestrator, SessionState  # noqa: E402
from recorder import SessionRecorder, dumps  # noqa: E402

BIG_FIELDS = ("injected_text", "full_text", "snapshot")
REPLAY_TYPES = ("marker", "chat")


def lan_ip() -> str:
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("10.255.255.255", 1))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "127.0.0.1"


def _make_outlet(key: str, default_name: str, default_type: str):
    sdef = stream_defs().get(key) or {}
    name = sdef.get("name") or default_name
    type_ = sdef.get("type") or default_type
    info = pylsl.StreamInfo(name, type_, 1, pylsl.IRREGULAR_RATE, pylsl.cf_string, f"gripsense-{key}-{socket.gethostname()}")
    info.desc().append_child_value("source", "backend")
    chans = info.desc().append_child("channels")
    chans.append_child("channel").append_child_value("label", "json")
    return pylsl.StreamOutlet(info)


class Hub:
    """Holds the one session, the participant socket and the dashboard sockets."""

    def __init__(self):
        self.participant: WebSocket | None = None
        self.p_lock = asyncio.Lock()
        self.p_backlog: deque = deque(maxlen=2000)
        self.dashboards: dict[WebSocket, asyncio.Queue] = {}
        self.replay: deque = deque(maxlen=400)
        self.last: dict[str, dict] = {}
        self.session: SessionState | None = None
        self.recorder: SessionRecorder | None = None
        self.orch: Orchestrator | None = None
        self.plan_full: list[dict] = []
        self.llm = LLMClient.from_env()
        self.marker_outlet = None
        self.inter_outlet = None
        self.last_features: dict | None = None
        self.last_interaction_ts: float | None = None
        self.last_marker_ts: float | None = None
        self.n_markers = 0
        self.n_interaction = 0

    # ---------------------------------------------------------------- outgoing
    async def send_participant(self, msg: dict) -> None:
        ws = self.participant
        if ws is None:
            # SPEC-GAP: messages for a disconnected participant page are kept and sent when it reconnects
            if self.session and not self.session.ended:
                self.p_backlog.append(msg)
            return
        try:
            async with self.p_lock:
                await ws.send_text(dumps(msg))
        except Exception:
            if self.session and not self.session.ended:
                self.p_backlog.append(msg)

    def broadcast(self, msg: dict) -> None:
        t = msg.get("type")
        if t in REPLAY_TYPES:
            self.replay.append(msg)
        elif t in ("session_started", "session_ended", "phase_update", "episode_update", "adaptation_update"):
            self.last[t] = msg
            if t == "session_started":
                self.replay.clear()
                for k in ("phase_update", "episode_update", "adaptation_update", "session_ended"):
                    self.last.pop(k, None)
        for q in list(self.dashboards.values()):
            if q.qsize() < 2000:
                q.put_nowait(msg)

    async def dashboard(self, msg: dict) -> None:
        self.broadcast(msg)

    # ---------------------------------------------------------------- markers
    def publish_marker(self, event: str, **extra) -> dict:
        s = self.session
        ts = pylsl.local_clock()
        m = {"event": event, "lsl_timestamp": ts, "unix_time": time.time(),
             "phase": s.phase if s else None,
             "task": (s.task or {}).get("id") if s and s.task else None}
        for k, v in extra.items():
            m[k if k not in ("event", "type", "stream") else f"{k}_"] = v
        txt = dumps(m)
        if self.marker_outlet is not None:
            self.marker_outlet.push_sample([txt], ts)
        self.last_marker_ts = ts
        self.n_markers += 1
        if self.recorder is not None and not self.recorder.closed:
            self.recorder.write_event(dict(json.loads(txt), stream="markers"))
        # SPEC-GAP: the dashboard never learns which episodes are repair episodes: the `repair` flag is stripped from
        # markers sent to it (it still sees repair_Fx replies and the adaptation card once a repair has happened).
        light = {k: v for k, v in json.loads(txt).items() if k not in BIG_FIELDS and k != "repair"}
        self.broadcast({"type": "marker", **light})
        return m

    # ---------------------------------------------------------------- session
    async def start_session(self, participant_id: str) -> None:
        a = load_assignment(participant_id)
        if a is None:
            await self.send_participant({"type": "session_error", "message": "Unknown participant ID"})
            return
        if self.session is not None and not self.session.ended:
            await self.end_session("new_session")
        tasks_full = [load_task("practice"), load_task(a["tasks"][0]), load_task(a["tasks"][1])]
        self.plan_full = [
            {"kind": "rest", "seconds": protocol.REST_S},
            {"kind": "practice", "seconds": protocol.PRACTICE_S, "task_index": 0, "task": tasks_full[0]},
            {"kind": "task", "seconds": protocol.TASK_S, "task_index": 1, "task": tasks_full[1]},
            {"kind": "pause", "seconds": protocol.PAUSE_S},
            {"kind": "task", "seconds": protocol.TASK_S, "task_index": 2, "task": tasks_full[2]},
        ]
        if not protocol.INCLUDE_PRACTICE:   # FIX3-B1
            self.plan_full = [p for p in self.plan_full if p["kind"] != "practice"]
        plan = [dict(p, task=public(p["task"])) if "task" in p else dict(p) for p in self.plan_full]
        self.p_backlog.clear()
        self.session = SessionState(participant_id=a["participant_id"], assignment=a, started_at=pylsl.local_clock())
        self.recorder = await asyncio.to_thread(SessionRecorder, a["participant_id"], a, self.llm.model)
        # SPEC-GAP: wait (max 4 s) until the Markers/Interaction recorders are connected so session_start lands in their CSVs
        await asyncio.to_thread(self.recorder.wait_connected, ("markers", "interaction"), 4.0)
        self.orch = Orchestrator(self.session, self.send_participant, self.dashboard, self.publish_marker, self.llm,
                                 on_chat=self.recorder.write_chat)
        features.start_session()
        self.broadcast({"type": "session_started", "participant_id": a["participant_id"],
                        "data_dir": str(self.recorder.dir)})
        self.publish_marker("session_start", participant_id=a["participant_id"], cell=a["cell"], tasks=a["tasks"],
                            model=self.llm.model)
        await self.send_participant({"type": "session_started", "plan": plan, "participant_id": a["participant_id"]})
        print(f"[session] started {a['participant_id']} -> {self.recorder.dir}", flush=True)

    async def end_session(self, reason: str) -> None:
        s, rec, orch = self.session, self.recorder, self.orch
        if s is None or s.ended:
            return
        if orch is not None and s.phase in ("practice", "task"):
            await orch.end_task(reason)
        if orch is not None:
            orch.cancel_all()
        self.publish_marker("session_end", reason=reason)
        s.ended = True
        s.phase = "ended"
        episodes = [{"episode": e.episode_id, "task": e.task_id, "task_index": e.task_index, "turn": e.turn,
                     "triggered": e.triggered, "trigger_source": e.trigger_source, "close_reason": e.close_reason,
                     "topic": e.topic, "parked_count": e.parked_count,   # FIX2-B1
                     "repair": e.repair}                                 # FIX3-B3: repair now depends on order
                    for e in s.all_episodes]
        if rec is not None:
            await asyncio.to_thread(rec.close, s.chat_history, {"end_reason": reason, "episodes": episodes})
        self.broadcast({"type": "session_ended", "data_dir": str(rec.dir) if rec else None})
        await self.send_participant({"type": "session_ended"})
        print(f"[session] ended ({reason}) -> {rec.dir if rec else '-'}", flush=True)

    # ---------------------------------------------------------------- participant messages
    async def on_participant(self, msg: dict) -> None:
        t = msg.get("type")
        if t == "start_session":
            await self.start_session(str(msg.get("participant_id", "")))
            return
        s, orch, rec = self.session, self.orch, self.recorder
        if t == "interaction_event":
            data = dict(msg.get("data") or {})
            ts = pylsl.local_clock()
            data["lsl_timestamp"] = ts
            if self.inter_outlet is not None:
                self.inter_outlet.push_sample([dumps(data)], ts)
            self.last_interaction_ts = ts
            self.n_interaction += 1
            features.add_interaction(data, ts)
            if rec is not None and s is not None and not s.ended:
                rec.write_event(dict(data, stream="interaction", phase=s.phase, task=(s.task or {}).get("id")))
            return
        if s is None or s.ended or orch is None:
            return
        if t == "phase_start":
            idx = int(msg.get("index", 0))
            if not (0 <= idx < len(self.plan_full)):
                return
            p = self.plan_full[idx]
            s.phase = p["kind"]
            s.phase_index = idx
            if p["kind"] in ("practice", "task"):
                orch.start_task(p["task"], p["task_index"])
            else:
                s.task = None
            features.reset_counters()
            self.publish_marker("phase_start", index=idx, kind=p["kind"], task_index=p.get("task_index"))
            self.broadcast({"type": "phase_update", "index": idx, "kind": p["kind"], "task_index": p.get("task_index"),
                            "task_title": (p.get("task") or {}).get("title"), "seconds": p["seconds"],
                            "unix_time": time.time()})
        elif t == "phase_end":
            idx = int(msg.get("index", s.phase_index))
            reason = msg.get("reason", "timer")
            kind = self.plan_full[idx]["kind"] if 0 <= idx < len(self.plan_full) else s.phase
            code = msg.get("code")
            if kind in ("practice", "task"):
                await orch.end_task(reason)
                if rec is not None:
                    if code is not None:
                        s.editor_code = code
                    rec.write_code(pylsl.local_clock(), (s.task or {}).get("id"), s.test_results, s.editor_code,
                                   event="phase_end", reason=reason)
            self.publish_marker("phase_end", index=idx, kind=kind, reason=reason)
        elif t == "chat_message":
            text = str(msg.get("content", ""))
            features.add_message(text)
            orch.spawn(orch.handle_message(text))
        elif t == "code_update":
            orch.update_code(str(msg.get("code", "")))
        elif t == "test_results":
            results = msg.get("results") or {}
            code = msg.get("code")
            if code is not None:
                orch.update_code(code)
            ts = pylsl.local_clock()
            self.publish_marker("run")
            if rec is not None:
                rec.write_code(ts, (s.task or {}).get("id"), results, s.editor_code, event="run")
            orch.spawn(orch.update_test_results(results))
        elif t == "feedback":
            orch.spawn(orch.handle_feedback(msg.get("message_index"), msg.get("value")))
        elif t == "probe_answer":
            orch.spawn(orch.handle_probe_answer(msg.get("answers") or {}))
        elif t == "apply_click":
            ep = s.current_episode
            # REVIEW B3: kind of the message the snippet came from, and the open episode, so a wrong fix is visible
            self.publish_marker("apply_click", message_index=msg.get("message_index"), mode=msg.get("mode"),
                                changed=msg.get("changed"),
                                kind=orch._message_kind(msg.get("message_index")),
                                episode=ep.episode_id if ep else None,
                                during_episode=ep is not None)
        elif t == "end_session":
            await self.end_session(str(msg.get("reason", "completed")))
        elif t == "researcher_trigger":   # FIX2-E1: Ctrl+Shift+Y pressed on the participant page (nothing shown there)
            if orch is not None and s and not s.ended:
                snap = (self.last_features or {}).get("signals")
                orch.spawn(orch.force_trigger(snap, via="key_participant_page"))

    # ---------------------------------------------------------------- dashboard messages
    async def on_dashboard(self, msg: dict) -> None:
        t = msg.get("type")
        if t == "force_trigger":
            if self.orch is not None and self.session and not self.session.ended:
                snap = (self.last_features or {}).get("signals")
                via = "key_dashboard" if msg.get("via") == "key" else "dashboard"
                self.orch.spawn(self.orch.force_trigger(snap, via=via))
        elif t == "sync_key":
            self.publish_marker("sync_key")
        elif t == "end_session":
            await self.end_session("researcher")

    # ---------------------------------------------------------------- feature loop
    def _backend_stream_status(self) -> list[dict]:
        rec = {r.key: r for r in (self.recorder.stream_recorders if self.recorder else [])}
        out = []
        now = pylsl.local_clock()
        for key, last in (("markers", self.last_marker_ts), ("interaction", self.last_interaction_ts)):
            sdef = stream_defs().get(key) or {}
            r = rec.get(key)
            out.append({"key": key, "name": sdef.get("name"), "type": sdef.get("type"), "source": "backend",
                        "live": True, "rate_hz": None, "nominal_hz": 0,
                        "samples_total": r.samples if r else None,
                        "seconds_since_last": round(now - last, 1) if last else None})
        return out

    async def feature_loop(self) -> None:
        while True:
            upd = float((sensors_config().get("features") or {}).get("update_s", 2))
            await asyncio.sleep(upd)
            try:
                s = self.session
                running = s is not None and not s.ended
                in_episode = bool(running and s.current_episode is not None)
                features.set_collecting(bool(running and s.phase in ("practice", "task") and not in_episode
                                             and s.open_probe is None))
                feat = await asyncio.to_thread(features.compute)
                rec_by_key = {r.key: r for r in (self.recorder.stream_recorders if self.recorder and running else [])}
                for st in feat["streams"]:
                    r = rec_by_key.get(st["key"])
                    st["samples_recorded"] = r.samples if r else None
                feat["streams"] = self._backend_stream_status() + feat["streams"]
                feat["phase"] = s.phase if s else None
                feat["in_episode"] = in_episode
                feat["session_running"] = running
                self.last_features = feat
                if running and self.recorder is not None:
                    self.recorder.write_features(feat, s.phase, in_episode)
                self.broadcast({"type": "features", **feat})
                if feat.get("rule") and running and self.orch is not None:
                    self.orch.spawn(self.orch.sensor_trigger(feat["signals"]))
            except Exception as e:  # never let the loop die
                print(f"[feature_loop] {type(e).__name__}: {e}", flush=True)


HUB: Hub | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global HUB
    HUB = Hub()
    HUB.marker_outlet = _make_outlet("markers", "GripSense-Markers", "Markers")
    HUB.inter_outlet = _make_outlet("interaction", "GripSense-Interaction", "Interaction")
    features.start_readers()
    loop_task = asyncio.create_task(HUB.feature_loop())
    yield
    loop_task.cancel()
    if HUB.session and not HUB.session.ended:
        await HUB.end_session("server_shutdown")
    features.stop_readers()


app = FastAPI(lifespan=lifespan)


@app.get("/api/health")
async def health():
    s = HUB.session if HUB else None
    return {
        "ok": True,
        "session": s.participant_id if s and not s.ended else None,
        "phase": s.phase if s else None,
        "llm_model": HUB.llm.model if HUB else None,
        "llm_keys": len(HUB.llm.keys) if HUB else 0,
        "data_dir": str(DATA_DIR),
    }


# SPEC-GAP: extra endpoint so scripts/start.ps1 can close and save a running session before stopping the backend.
@app.post("/api/end_session")
async def api_end_session():
    """Used by scripts/start.ps1 to close a running session cleanly before stopping the backend."""
    s = HUB.session if HUB else None
    if s is None or s.ended:
        return {"ended": False}
    await HUB.end_session("stopped_by_start_script")
    return {"ended": True, "data_dir": str(HUB.recorder.dir) if HUB.recorder else None}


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
    # flush anything sent while the page was offline
    while hub.p_backlog:
        await hub.send_participant(hub.p_backlog.popleft())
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
                print(f"[participant] error handling {msg.get('type')}: {type(e).__name__}: {e}", flush=True)
    except WebSocketDisconnect:
        pass
    except Exception as e:
        print(f"[participant] socket error: {type(e).__name__}: {e}", flush=True)
    finally:
        if hub.participant is ws:
            hub.participant = None


@app.websocket("/ws/dashboard")
async def ws_dashboard(ws: WebSocket):
    await ws.accept()
    hub = HUB
    q: asyncio.Queue = asyncio.Queue()
    # state for a dashboard that opens mid-session
    s = hub.session
    if "session_started" in hub.last:
        q.put_nowait(hub.last["session_started"])
    for k in ("phase_update", "episode_update", "adaptation_update", "session_ended"):
        if k in hub.last:
            q.put_nowait(hub.last[k])
    for m in list(hub.replay):
        q.put_nowait(m)
    if s is None:
        q.put_nowait({"type": "idle"})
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
            await hub.on_dashboard(msg)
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
    keys = LLMClient.from_env().keys
    print("GripSense-LLM backend on http://0.0.0.0:8000", flush=True)
    print(f"  Participant page: http://localhost:5173/      (LAN: http://{ip}:5173/)", flush=True)
    print(f"  Dashboard:        http://localhost:5173/dashboard   (LAN: http://{ip}:5173/dashboard)", flush=True)
    print(f"  LLM keys configured: {len(keys)}", flush=True)
    uvicorn.run(app, host=os.getenv("BACKEND_HOST", "0.0.0.0"), port=int(os.getenv("BACKEND_PORT", "8000")),
                log_level="warning", ws_ping_interval=20, ws_ping_timeout=60)


if __name__ == "__main__":
    main()
