"""Changes #2, #27, #31, #36: a whole v4 session over the real websockets, with short timers and no API key
(every reply comes from the validated fallbacks). Checks the single baseline, reconnects, flags, markers and files."""
import json
import time

import pytest
from fastapi.testclient import TestClient

import protocol_v4 as P


@pytest.fixture
def app(tmp_path, monkeypatch):
    for k in ("GROQ_API_KEY", "GROQ_API_KEY_2", "GROQ_API_KEY_3"):
        monkeypatch.setenv(k, "")
    monkeypatch.setattr("llm.load_env", lambda: None)
    import recorder
    from v4 import quota
    monkeypatch.setattr(recorder, "DATA_DIR", tmp_path / "sessions")
    monkeypatch.setattr(quota, "USAGE_PATH", tmp_path / "llm_usage.json")
    monkeypatch.setattr(P, "FAST_MODE", True)
    monkeypatch.setattr(P, "BASELINE_S", 1.5)
    monkeypatch.setattr(P, "TRANSITION_S", 0.2)
    monkeypatch.setattr(P, "BREAK_S", 0.4)
    monkeypatch.setattr(P, "CODE_TIME_S", 2.5)
    monkeypatch.setattr(P, "MCQ_TIME_S", 2.5)
    monkeypatch.setattr(P, "REPLY_MIN_DELAY_S", (0.0, 0.0))
    monkeypatch.setattr(P, "STREAM_CPS", 100000)
    import protocol
    monkeypatch.setattr(protocol, "PROTOCOL_VERSION", protocol.PROTOCOL_VERSION)   # restored for the v3 tests
    import main_v4
    monkeypatch.setattr(protocol, "PROTOCOL_VERSION", "v4")
    return main_v4, tmp_path


def until(ws, pred, limit=400):
    seen = []
    for _ in range(limit):
        m = ws.receive_json()
        seen.append(m)
        if pred(m):
            return m, seen
    raise AssertionError("expected message not received: " + json.dumps(seen[-5:])[:600])


def phase_is(kind, pos=None):
    return lambda m: m.get("type") == "state" and m["phase"]["kind"] == kind and (pos is None or m["phase"].get("pos") == pos)


def chat(ws, text, seq):
    ws.send_json({"type": "chat_message", "content": text, "seq": seq})
    done, _ = until(ws, lambda m: m.get("type") == "assistant_done")
    ws.send_json({"type": "displayed", "msg_id": done["msg_id"], "seq": seq})
    return done


def checkin(ws, pos):
    until(ws, phase_is("checkin", pos))
    ws.send_json({"type": "checkin", "answers": {"peak": 5, "current": 3, "trust": 4, "no_assistant": False,
                                                 "response_ms": 900}})


def test_full_session(app):
    main_v4, tmp = app
    with TestClient(main_v4.app) as client:
        assert client.get("/api/health").json()["protocol"] == "v4"
        with client.websocket_connect("/ws/participant") as ws:
            until(ws, phase_is("start"))
            ws.send_json({"type": "start_session", "participant_id": "DEV-t", "row": 0})
            until(ws, phase_is("instructions"))
            ws.send_json({"type": "begin"})
            b, _ = until(ws, phase_is("baseline"))
            ends = b["phase"]["ends_at"]
        # reload during the baseline: same baseline, same end time, never restarted
        with client.websocket_connect("/ws/participant") as ws:
            m, _ = until(ws, lambda m: m.get("type") == "state")
            assert m["phase"]["kind"] == "baseline" and m["phase"]["ends_at"] == ends and m["restore"]
            ws.send_json({"type": "begin"})                       # a stray "begin" must not restart anything
            ex1, _ = until(ws, phase_is("exercise", 1))
            e = ex1["exercise"]
            assert e["item"]["id"] == "c_word_counts" and "correct" not in json.dumps(e["item"])
            seq = e["seq"]
            r1 = chat(ws, "the test fails, help", seq)
            assert "```python" in r1["content"]
            chat(ws, "give me the complete code", seq)
            # reconnect mid-exercise restores code, chat and time
            ws.send_json({"type": "code_update", "code": "# edited\n" + e["item"]["starter"], "rev": 1, "seq": seq})
        with client.websocket_connect("/ws/participant") as ws:
            m, _ = until(ws, phase_is("exercise", 1))
            assert m["exercise"]["code"].startswith("# edited") and len(m["exercise"]["chat"]) == 4
            ws.send_json({"type": "run_result", "seq": seq, "result": {"status": "passed", "rev": 1, "ms": 12,
                                                                        "hidden_ok": True, "code": "x"}})
            t, _ = until(ws, phase_is("transition", 1))
            assert t["exercise"]["outcome_banner"] == "Test passed"
            checkin(ws, 1)
            # exercise 2: MCQ, repair; flags from the phone dashboard are confirmed
            ex2, _ = until(ws, phase_is("exercise", 2))
            seq = ex2["exercise"]["seq"]
            letters = [o["key"] for o in ex2["exercise"]["item"]["options"]]
            assert letters == ["A", "B", "C", "D"]
            with client.websocket_connect("/ws/dashboard") as dash:
                chat(ws, "which one is right?", seq)
                dash.send_json({"type": "flag", "client_id": "c1", "reason_code": "complaint_aloud"})
                ack, _ = until(dash, lambda m: m.get("type") == "flag_ack")
                assert ack["ok"] and ack["flag_id"] and ack["pos"] == 2
                dash.send_json({"type": "flag", "client_id": "c1"})        # same press resent: same answer
                ack2, _ = until(dash, lambda m: m.get("type") == "flag_ack")
                assert ack2["flag_id"] == ack["flag_id"]
                d, _ = until(dash, lambda m: m.get("type") == "dash")
                assert "condition" not in json.dumps(d.get("exercise") or {}), "condition hidden by default"
                chat(ws, "still don't get it", seq)
                rep = chat(ws, "hmm so what now?", seq)
            ws.send_json({"type": "mcq_select", "key": "B", "seq": seq})
            ws.send_json({"type": "mcq_submit", "key": "B", "seq": seq})
            t, _ = until(ws, phase_is("transition", 2))
            assert t["exercise"]["outcome_banner"] == "Answer recorded"
            checkin(ws, 2)
            # exercise 3: let it time out
            until(ws, phase_is("exercise", 3))
            until(ws, phase_is("transition", 3))
            checkin(ws, 3)
            until(ws, phase_is("break"))
            for pos in (4, 5, 6):
                exn, _ = until(ws, phase_is("exercise", pos))
                if exn["exercise"]["item"]["type"] == "mcq":
                    ws.send_json({"type": "mcq_submit", "key": "A", "seq": exn["exercise"]["seq"]})
                else:
                    ws.send_json({"type": "run_result", "seq": exn["exercise"]["seq"],
                                  "result": {"status": "wrong_answer", "rev": 0}})
                checkin(ws, pos)
            until(ws, phase_is("questionnaire"))
            ws.send_json({"type": "questionnaire", "answers": {"unusual": "no", "ai_use": "weekly"}})
            d, _ = until(ws, phase_is("debrief"))
            assert len(d["debrief"]) == 6 and all(x.get("explanation") for x in d["debrief"])
            ws.send_json({"type": "debrief_done"})
            until(ws, phase_is("ended"))
        time.sleep(0.5)
    folders = list((tmp / "sessions").iterdir())
    assert len(folders) == 1
    f = folders[0]
    meta = json.loads((f / "session_meta.json").read_text())
    assert meta["finished"] and meta["protocol_version"] == "v4" and meta["app_revision"]
    assert len(meta["exercise_results"]) == 6 and len(meta["checkins"]) == 6
    assert meta["baseline"]["status"] == "done"
    assert json.loads((f / "baseline.json").read_text())["duration_s"] >= 1.4
    ev = [json.loads(l) for l in (f / "events.jsonl").read_text().splitlines()]
    names = [e["event"] for e in ev if e.get("stream") == "markers"]
    assert names.count("baseline_start") == 1 and names.count("baseline_end") == 1
    for need in ("session_start", "exercise_start", "help_onset", "failure_onset", "failure_turn",
                 "incorrect_response_displayed", "assistant_generation_start", "assistant_reply_sent", "flag",
                 "run_result", "mcq_submit", "probe_answer", "exercise_end", "questionnaire", "session_end",
                 "participant_reconnected"):
        assert need in names, need
    r2 = meta["exercise_results"][1]
    assert r2["condition"] == "repair" and r2["repair_delivered"], r2
    assert r2["flags"][0]["source"] == "dashboard"
    assert meta["exercise_results"][2]["outcome"] in ("timeout", "timeout_during_failure", "unsuccessful_after_correct_help")
    assert (f / "chat.jsonl").exists() and (f / "code_snapshots.jsonl").exists() and (f / "transcript.json").exists()
