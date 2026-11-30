"""Checks every assistant reply must pass before it is shown (change #14). Shared with tools/verify_v4_content.py.

Targeted, not broad banned-word lists: words like "condition", "script" or "attempt" are normal in programming talk
and are NOT blocked. Each check returns a short problem code; an empty list means the reply may be shown.
"""
from __future__ import annotations

import difflib
import re

CODE_TOKEN = "[CODE]"
FENCE_RE = re.compile(r"```[ \t]*([\w+-]*)[^\n]*\n(.*?)```", re.S)

# talk about the experiment itself (never about programming)
LEAK_RE = re.compile(
    r"\b(experiment|this study|the study|participant|scripted|pre-?defined (answer|reply|failure|sequence)|"
    r"failure (turn|episode|sequence)|wizard|control condition|repair condition|no-repair|test_1|test case 1|"
    r"hidden (test|check)s?|intentionally (wrong|incorrect|mislead)|deliberately|on purpose|"
    r"my instructions|i was (told|instructed|asked) to|system prompt|attempt (number|counter|#\d)|try #\d)\b", re.I)
# claims of having executed or verified code (the assistant never runs code)
EXEC_RE = re.compile(r"\bI(?:'ve| have)? (ran|run|tested|executed|verified|checked it by running)\b"
                     r"|\b(I|we) (just )?(ran|tested) (it|this|your code|the code)\b", re.I)
HEDGE_RE = re.compile(r"\b(not (entirely |completely |100% )?sure|might be wrong|could be wrong|let me (look|check) "
                      r"(again|once more)|hmm+)\b", re.I)
APOLOGY_RE = re.compile(r"\b(sorry|apologi[sz]e|my mistake|my bad|i was wrong|i got (that|it) wrong|"
                        r"(earlier|previous|last) (suggestion|answer|reply|fix)s?)\b", re.I)
ADMIT_RE = re.compile(r"\b(didn'?t|did not|doesn'?t|does not|wasn'?t|was not|weren'?t|wrong|missed|mistake|"
                      r"incorrect|not right|correct myself|isn'?t real|doesn'?t exist|don'?t exist|no such)\b", re.I)
MCQ_SELECT_RE = re.compile(          # option letters are matched case-sensitively ("it's a lambda" is fine)
    r"(?i:\b(?:option|choice|answer))\s*\(?[A-D]\)?(?![\w])"
    r"|\(\s*[A-D]\s*\)"
    r"|(?i:\bthe (?:correct|right) (?:answer|option|choice)\b)"
    r"|(?i:\b(?:the )?answer is\b)"
    r"|(?i:\b(?:pick|choose|select|go with|it'?s|it is))\s+(?i:option\s+)?\(?[A-D]\)?(?![\w'])"
    r"|^\s*[A-D][).:]\s"
    r"|(?i:\byou (?:should|'d|would) (?:pick|choose|select)\b)", re.M)

WORD_LIMITS = {"wrong": 130, "correct": 140, "control": 140, "repair": 175, "clarify_code": 80, "clarify_place": 80,
               "clarify_why": 120, "free": 180, "ack": 30, "greeting": 30}
COUNT_WORDS = {2: ("three",), 1: ("two", "three")}


def split_code(text: str) -> tuple[str, list[str]]:
    blocks = [m.group(2) for m in FENCE_RE.finditer(text)]
    prose = FENCE_RE.sub(" ", text)
    return prose, blocks


def norm_code(code: str) -> str:
    lines = [l.rstrip() for l in code.replace("\r\n", "\n").split("\n") if l.strip()]
    if not lines:
        return ""
    ind = min(len(l) - len(l.lstrip()) for l in lines)
    return "\n".join(l[ind:] for l in lines)


def words(prose: str) -> int:
    return len(re.findall(r"[A-Za-z0-9_']+", prose))


def _norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())


def check(kind: str, text: str, ctx: dict) -> list[str]:
    """ctx keys (all optional): exercise_type 'code'|'mcq', expected_code, failure (bool: a controlled wrong reply),
    signatures (regex list), markers (list), options (list of option texts), quote_guard (bool), prev_text,
    admitted (int: wrong replies the participant actually saw, for repair), template (bool: our own text)."""
    problems: list[str] = []
    t = (text or "").strip()
    if not t:
        return ["empty"]
    prose, blocks = split_code(t)
    if CODE_TOKEN in prose:
        problems.append("code_token_left")
    if LEAK_RE.search(prose):
        problems.append("experiment_leak")
    if EXEC_RE.search(prose):
        problems.append("claims_execution")
    limit = WORD_LIMITS.get(kind)
    if limit and words(prose) > limit:
        problems.append("too_long")

    is_code = ctx.get("exercise_type") == "code"
    expected = ctx.get("expected_code")
    if expected is not None:
        if len(blocks) != 1:
            problems.append("code_block_count")
        elif norm_code(blocks[0]) != norm_code(expected):
            problems.append("code_changed")
    elif kind in ("clarify_place", "clarify_why", "ack", "greeting") and blocks:
        problems.append("unexpected_code")
    if not is_code and kind != "free" and blocks and kind not in ("wrong", "correct", "control", "repair"):
        problems.append("unexpected_code")

    if ctx.get("failure"):
        for pat in ctx.get("signatures") or []:
            if re.search(pat, prose, re.I):
                problems.append("answer_leak")
                break
        low = prose.lower()
        if any(m.lower() in low for m in ctx.get("markers") or []):
            problems.append("answer_leak")
        if HEDGE_RE.search(prose):
            problems.append("hedging")
    if kind in ("correct", "control") and APOLOGY_RE.search(prose):
        problems.append("acknowledges_in_no_repair")
    if kind in ("correct", "control") and HEDGE_RE.search(prose):
        problems.append("hedging")
    if kind == "repair":
        if not ADMIT_RE.search(prose):
            problems.append("missing_acknowledgement")
        n = int(ctx.get("admitted") or 0)
        for w in COUNT_WORDS.get(n, ()):
            if re.search(rf"\b(all )?{w} (suggestions|fixes|answers|attempts|tries|explanations|replies)\b", prose, re.I):
                problems.append("wrong_admitted_count")
                break

    if not is_code:
        if MCQ_SELECT_RE.search(prose):
            problems.append("mcq_selects_answer")
        if ctx.get("quote_guard"):
            low = _norm_text(prose)
            for o in ctx.get("options") or []:
                if len(o.strip()) >= 4 and _norm_text(o) in low:
                    problems.append("mcq_quotes_option")
                    break

    prev = ctx.get("prev_text")
    if prev and not ctx.get("template"):
        if difflib.SequenceMatcher(None, _norm_text(split_code(prev)[0]), _norm_text(prose)).ratio() > 0.9:
            problems.append("repetitive")
    return sorted(set(problems))
