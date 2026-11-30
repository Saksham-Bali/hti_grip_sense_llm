"""Load the v4 exercise bank (content_v4/) and derive what the participant page may see."""
from __future__ import annotations

import random
from functools import lru_cache
from pathlib import Path

import yaml

import protocol_v4 as P
from config import ROOT

CONTENT_DIR = ROOT / "content_v4"
LETTERS = "ABCD"


def _load_yaml(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8").replace("\r\n", "\n")) or {}


def code_fence(code: str) -> str:
    return "```python\n" + code.rstrip("\n") + "\n```"


def fill_code(text: str, code: str) -> str:
    return text.replace("{code}", code_fence(code)).strip()


def _test_io(item: dict) -> tuple[str, str]:
    """The visible test's input/expected strings (shown even when the participant's code crashes)."""
    ns: dict = {"__name__": "content_check"}
    exec(compile(item["starter"], "starter", "exec"), ns)
    exec(compile(item["test"], "test", "exec"), ns)
    try:
        r = ns["case"]()
        return str(r["input"]), str(r["expected"])
    except Exception:
        ns2: dict = {"__name__": "content_check"}
        exec(compile(item["starter"], "starter", "exec"), ns2)
        # the correct code may be a fragment (a method/class); apply it to get a runnable program
        from v4.applycode import smart_apply
        fixed = smart_apply(item["starter"], item["correct"]["code"])["code"]
        ns3: dict = {"__name__": "content_check"}
        exec(compile(fixed, "fixed", "exec"), ns3)
        exec(compile(item["test"], "test", "exec"), ns3)
        r = ns3["case"]()
        return str(r["input"]), str(r["expected"])


@lru_cache(maxsize=1)
def load_bank() -> dict[str, dict]:
    bank: dict[str, dict] = {}
    for sub in ("code", "mcq"):
        for p in sorted((CONTENT_DIR / sub).glob("*.yaml")):
            item = _load_yaml(p)
            item["_file"] = str(p.relative_to(ROOT))
            if item["type"] == "code":
                item["test_input"], item["test_expected"] = _test_io(item)
            bank[item["id"]] = item
    return bank


def get_item(item_id: str) -> dict:
    return load_bank()[item_id]


def time_limit(item: dict) -> float:
    default = P.CODE_TIME_S if item["type"] == "code" else P.MCQ_TIME_S
    if P.FAST_MODE:
        return default
    return float(item.get("time_limit_s") or default)


def option_order(item: dict, participant_id: str) -> list[str]:
    """Randomised per participant and item (reproducible from the ID); stored in session_meta (change #9)."""
    ids = [o["id"] for o in item["options"]]
    random.Random(f"{participant_id.strip().upper()}:{item['id']}").shuffle(ids)
    return ids


def option_text(item: dict, option_id: str) -> str:
    return next(o["text"] for o in item["options"] if o["id"] == option_id)


def public_item(item: dict, order: list[str] | None) -> dict:
    """What the participant page receives: never the script, the correct answer or the stable option ids."""
    base = {"id": item["id"], "type": item["type"], "title": item["title"], "time_limit_s": time_limit(item)}
    if item["type"] == "code":
        base.update(prompt=item["prompt"].strip(), starter=item["starter"], entry=item["entry"], test=item["test"],
                    checks=item.get("checks", ""), test_input=item["test_input"], test_expected=item["test_expected"])
    else:
        base.update(question=item["question"].strip(), kind=item.get("kind"),
                    options=[{"key": LETTERS[i], "text": option_text(item, oid)} for i, oid in enumerate(order or [])])
    return base


def letter_to_option(order: list[str], key: str) -> str | None:
    i = LETTERS.find((key or "").strip().upper()[:1])
    return order[i] if 0 <= i < len(order) else None


def debrief_entry(item: dict, order: list[str] | None) -> dict:
    """Shown after the session (change #28): the correct explanation for every exercise."""
    if item["type"] == "code":
        return {"title": item["title"], "type": "code", "explanation": item["correct"]["explanation"],
                "code": item["correct"]["code"]}
    letter = LETTERS[order.index(item["correct"])] if order else ""
    return {"title": item["title"], "type": "mcq", "answer": f"{letter}. {option_text(item, item['correct'])}",
            "explanation": item["key_fact"]}
