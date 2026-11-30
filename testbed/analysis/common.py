"""Shared loaders for the analysis scripts."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))
SESSIONS = ROOT / "data" / "sessions"


def load_jsonl(path: Path) -> list[dict]:
    out = []
    if not path.exists():
        return out
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    pass  # a line cut short by a crash
    return out


def load_session(d: Path) -> dict | None:
    meta_p = d / "session_meta.json"
    if not meta_p.exists():
        return None
    meta = json.loads(meta_p.read_text(encoding="utf-8"))
    events = load_jsonl(d / "events.jsonl")
    markers = sorted((e for e in events if e.get("stream") == "markers"), key=lambda e: e["lsl_timestamp"])
    interaction = sorted((e for e in events if e.get("stream") == "interaction"), key=lambda e: e["lsl_timestamp"])
    tp = d / "transcript.json"
    transcript = json.loads(tp.read_text(encoding="utf-8")) if tp.exists() else []
    return {
        "dir": d,
        "meta": meta,
        "markers": markers,
        "interaction": interaction,
        "transcript": transcript,
        "code": load_jsonl(d / "code_snapshots.jsonl"),
    }


def session_dirs(finished_only: bool = True, version: str = "v3") -> list[Path]:
    out = []
    if not SESSIONS.exists():
        return out
    for d in sorted(SESSIONS.iterdir()):
        mp = d / "session_meta.json"
        if not d.is_dir() or not mp.exists():
            continue
        try:
            meta = json.loads(mp.read_text(encoding="utf-8"))
        except Exception:
            continue
        if meta.get("protocol_version") != version:
            continue
        if finished_only and not meta.get("finished"):
            continue
        out.append(d)
    return out


def task_phases(markers: list[dict]) -> list[dict]:
    """[{task, task_index, start, end}] for every task phase (practice excluded)."""
    phases = []
    cur = None
    for m in markers:
        if m["event"] == "phase_start":
            if cur is not None:
                cur["end"] = m["lsl_timestamp"]
                cur = None
            if m.get("kind") == "task":
                cur = {"task": m.get("task"), "task_index": m.get("task_index"), "start": m["lsl_timestamp"], "end": None}
                phases.append(cur)
        elif m["event"] in ("phase_end", "session_end") and cur is not None:
            cur["end"] = m["lsl_timestamp"]
            cur = None
    for p in phases:
        if p["end"] is None:
            p["end"] = markers[-1]["lsl_timestamp"] if markers else p["start"]
    return phases
