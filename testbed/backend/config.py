"""Paths and loaders for config and study content (spec 6.1)."""
from __future__ import annotations

import csv
from functools import lru_cache
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = ROOT / "config"
CONTENT_ROOT = ROOT / "content"
DATA_DIR = ROOT / "data" / "sessions"
WEBCAM_DIR = ROOT / "data" / "webcam"


def _read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8").replace("\r\n", "\n")


def load_yaml(path) -> dict:
    return yaml.safe_load(_read_text(Path(path))) or {}


@lru_cache(maxsize=1)
def _sensors_cached(mtime: float) -> dict:
    return load_yaml(CONFIG_DIR / "sensors.yaml")


def sensors_config() -> dict:
    """Parsed config/sensors.yaml (re-read when the file changes)."""
    p = CONFIG_DIR / "sensors.yaml"
    return _sensors_cached(p.stat().st_mtime)


def adaptation_config() -> dict:
    return load_yaml(CONFIG_DIR / "adaptation.yaml")


def load_task(task_id: str) -> dict:
    d = CONTENT_ROOT / task_id
    meta = load_yaml(d / "meta.yaml")
    script_path = d / "script.yaml"
    script = load_yaml(script_path) if script_path.exists() else {"episodes": {}}
    if not script.get("episodes"):
        script["episodes"] = {}
    return {
        "id": meta.get("id", task_id),
        "title": meta.get("title", task_id),
        "concept": meta.get("concept", ""),
        "entry": meta.get("entry"),
        "tests": list(meta.get("tests") or []),
        "wrong_fix_signatures": meta.get("wrong_fix_signatures") or {},
        "topics": meta.get("topics") or {},                  # FIX2-B1
        "fix_signatures": meta.get("fix_signatures") or {},  # FIX2-B6
        "starter_code": _read_text(d / "starter.py"),
        "tests_code": _read_text(d / "tests.py"),
        "task_md": _read_text(d / "task.md"),
        "script": script,
    }


PUBLIC_TASK_KEYS = ("id", "title", "entry", "tests", "starter_code", "tests_code", "task_md")


def public(task: dict) -> dict:
    """The task as sent to the participant page: never the script."""
    return {k: task[k] for k in PUBLIC_TASK_KEYS}


def load_assignment(participant_id: str) -> dict | None:
    pid = (participant_id or "").strip().lower()
    if not pid:
        return None
    with open(CONFIG_DIR / "assignment.csv", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if (row.get("participant_id") or "").strip().lower() == pid:
                t1, t2 = row["task1"].strip(), row["task2"].strip()

                def _set(s: str) -> set:
                    return {x.strip() for x in (s or "").split("+") if x.strip()}

                return {
                    "participant_id": row["participant_id"].strip(),
                    "cell": int(row["cell"]),
                    "tasks": [t1, t2],
                    "repair": {t1: _set(row["task1_repair"]), t2: _set(row["task2_repair"])},
                }
    return None


def stream_defs() -> dict:
    """The `streams` block of sensors.yaml."""
    return sensors_config().get("streams", {}) or {}
