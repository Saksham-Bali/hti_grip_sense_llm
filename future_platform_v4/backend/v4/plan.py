"""Exercise plan for one participant from the predefined schedule (config/v4_schedule.yaml, change #3)."""
from __future__ import annotations

import re

import yaml

from config import CONFIG_DIR
from v4 import content

SCHEDULE_PATH = CONFIG_DIR / "v4_schedule.yaml"


def load_schedule() -> list[list[dict]]:
    data = yaml.safe_load(SCHEDULE_PATH.read_text(encoding="utf-8")) or {}
    return [list(r) for r in data.get("rows") or []]


def participant_number(pid: str) -> int | None:
    m = re.search(r"(\d+)", pid or "")
    return int(m.group(1)) if m else None


def is_dev(pid: str) -> bool:
    return (pid or "").strip().upper().startswith("DEV")


def valid_participant_id(pid: str) -> bool:
    """P<number> for real participants, DEV<anything> for tests and demos."""
    p = (pid or "").strip()
    return bool(re.fullmatch(r"[Pp]\d{1,3}", p)) or is_dev(p)


def schedule_row(pid: str, row_override: int | None = None) -> int:
    rows = load_schedule()
    if row_override is not None and is_dev(pid):
        return int(row_override) % len(rows)
    k = participant_number(pid)
    if k is None:
        return 0
    return (k - 1) % len(rows)


def make_plan(pid: str, row_override: int | None = None) -> dict:
    rows = load_schedule()
    r = schedule_row(pid, row_override)
    exercises = []
    for pos, e in enumerate(rows[r], start=1):
        item = content.get_item(e["item"])
        order = content.option_order(item, pid) if item["type"] == "mcq" else None
        exercises.append({"pos": pos, "type": item["type"], "item": item["id"], "condition": e["condition"],
                          "option_order": order, "time_limit_s": content.time_limit(item)})
    return {"row": r, "exercises": exercises}
