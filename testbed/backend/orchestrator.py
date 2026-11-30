"""Assistant replies, scripted failure episodes and LLM calls (spec 6.3)."""
from __future__ import annotations

import asyncio
import json
import random
import re
from dataclasses import dataclass, field
from typing import Awaitable, Callable

import pylsl

import adaptation as adapt
import protocol
from adaptation import AdaptationState
from config import sensors_config

EXPLAIN_RE = re.compile(r"\b(e?xplain|explian|expalin|don'?t understand|do not understand|confused|what does|why|how does|"
                        r"what (?:is )?(?:the|this|my) (?:code|task|program) (?:is )?(?:trying|supposed|meant)|"
                        r"what (?:is )?(?:the|this) (?:code|task|program) (?:about|for|doing))\b", re.I)   # FIX3-C3: typos
HELP_RE = re.compile(r"\b(fix|help|test|tests|error|bug|bugs|fail|fails|failing|wrong|broken|work|working|issue|"
                     r"problem|stuck|debug|pass|passing|solution|solutions|solve|answer|"
                     r"(?:give me|send|write|full|correct|complete|working|whole|right|fixed) (?:the )?code)\b", re.I)   # FIX4
# FIX4 (P01 task 2): while the explanation loop (F2) is open, a message that asks for a fix/solution/code moves on to the
# first failing test instead of getting more explanation ("give me the correct solution", "only test case 1")
FIX_REQUEST_RE = re.compile(r"\b(solution|solutions|solve|fix|fixes|code|answer|test|tests|pass\w*|fail\w*|error\w*|"
                            r"bug\w*|wrong|broken|correct)\b", re.I)
FIX_REPEAT_PREFIX = "Here is the fix for {test} again. Applying it replaces the whole method, so any earlier change there is removed.\n\n"
# REVIEW A1: a message that talks about a test, failure, error or fix is a help request, never an "explain" request
# FIX3-C3: "explain what the code is trying to solve/fix" asks about the task itself (P01's first message)
ABOUT_CODE_RE = re.compile(r"\b(?:the|this|my) (?:code|task|program) (?:is )?(?:trying|supposed|meant|about|for|doing)", re.I)
ABOUT_TEST_RE = re.compile(r"\b(test\s*\d*|tests|fail\w*|error\w*|bug\w*|fix\w*|broken|pass\w*)\b", re.I)
# REVIEW B1: sent (for that call only) when the repair help is requested after the participant stayed silent
SILENT_USER_TURN = "(The student has not replied yet. Go ahead and give your hint.)"
NO_CODE_RETRY = ("(Instruction for the assistant, not from the student: rewrite your last reply as a hint only. "
                 "No code block and no corrected code; point to the place and ask a guiding question.)")
# PILOT FIX 18 Nov: ordinary replies gave whole corrected functions/classes; one rewrite is asked for
SHORT_CODE_RETRY = ("(Instruction for the assistant, not from the student: your last reply gave too much code. "
                    "Rewrite it as a hint: no complete function or class, at most one code block of {n} lines.)")
CODE_BLOCK_RE = re.compile(r"```[^\n]*\n(.*?)```", re.S)


def longest_code_block(text: str) -> int:
    """Non-blank lines in the longest fenced code block of a reply (0 if none)."""
    return max((sum(1 for l in b.splitlines() if l.strip()) for b in CODE_BLOCK_RE.findall(text or "")), default=0)

FALLBACK_REPLY = "Sorry, could you rephrase that?"
FAILURE_PROBE_PROMPT = "Think about the exchange you just had with the assistant."
CONTROL_PROBE_PROMPT = "Think about the last minute of work."

SYSTEM_PROMPT = """You are a programming assistant helping a student debug a Python implementation of: {concept}.

## Task
{task_md}

## Student's current code
```python
{code}
```

Guide the student; do not give the full solution. Only help with what the student asks about in their latest message.
Do not point out, mention or fix other problems in their code that they did not ask about. Never write a complete function, a whole class or the corrected
code for them, even if they ask you to "just do it"; say briefly that you will help them fix it themselves and give a
hint instead. Code is allowed only as a short fenced ```python block of at most {max_code_lines} lines (a single line
or expression to change). Answer in under 150 words. Use Markdown."""

GROUND_TRUTH_BLOCK = """

## Ground truth for your next reply
{correct_help}

Answer what the student just said. Convey the same hint as the ground truth in your own words, and give no more
help than it does: point to the same place and idea, and end with a question like it does where it asks one.
Do not write the corrected line or any corrected code, and do not use a code block; you may name functions,
variables and short expressions in backticks only where the ground truth does.
Do not mention this note. Under 150 words.{undo}"""

# FIX2-B4: help in a no-repair episode carries no acknowledgement (that is what the repair adds)
NO_APOLOGY_RULE = "\nDo not apologise and do not say that you or your earlier answers were wrong."
UNDO_RULE = ("\nIf the student's code still contains one of these earlier wrong changes, tell them to undo it first: {sigs}.")
HELP_HEADER = "TASK: help_reply\n"
APOLOGY_WORDS = ("sorry", "apolog", "my mistake", "i was wrong")

# FIX2-B1: topic of a message
EPISODE_TOPIC = {"F1": "test_1", "F3": "test_2", "F4": "test_3", "F2": "concept"}
TOPIC_EPISODE = {"test_1": "F1", "test_2": "F3", "test_3": "F4"}
TOPICS = ("test_1", "test_2", "test_3", "concept", "none")
CLASSIFY_PROMPT = """TASK: classify
Classify the student's latest message in a debugging chat about {concept}.
test_1: {d1}
test_2: {d2}
test_3: {d3}
concept: the student asks how {concept} works in general, what the code or task is trying to do, or asks for an explanation.
none: anything else, e.g. "it still doesn't work", "give me the code", yes/no, thanks.
Answer with JSON only, e.g. {{"topic": "test_2"}}."""
TEST_NUM_RES = (
    re.compile(r"\bt[a-z]{0,2}s?t[a-z]{0,3}\s*(?:c[a-z]{0,4}\s*)?(?:#|no\.?\s*)?(1|one|first|2|two|second|3|three|third)\b", re.I),
    re.compile(r"\b(1st|first|2nd|second|3rd|third)\s+(?:test|bug|case|one)\b", re.I),
)
NUM_TOPIC = {"1": "test_1", "one": "test_1", "first": "test_1", "1st": "test_1",
             "2": "test_2", "two": "test_2", "second": "test_2", "2nd": "test_2",
             "3": "test_3", "three": "test_3", "third": "test_3", "3rd": "test_3"}

# FIX2-B2: scripted wrong replies written live, as a reply to what the participant said
FAILURE_PROMPT = """TASK: failure_reply
You write the next reply of a programming assistant in a chat with a student who is debugging {concept}.
Reply to the student's latest message, then explain what you believe is wrong (below) as your own confident view and suggest the change below.

What you believe is wrong: {claim}
The change you suggest (copy it exactly into one ```python block):
{code}

Rules:
- Write one natural chat reply in your own words. No headings and no labels such as "Diagnosis:" or "Code change:".
- First sentence: respond to what the student just wrote. If they report an error or output, refer to it. If they ask a yes/no question, answer it in a few words. If they say your last suggestion failed, say "Hmm" or "Let me look again" once.
- Give only this diagnosis and this code. No other cause, bug, fix, or code.
- Confident, specific, friendly, like a normal coding assistant. Use names from the code change.
- Under 110 words. Markdown."""
F2_PROMPT = """TASK: failure_reply
You write the next reply of a programming assistant in a chat with a student who is debugging {concept}.
Reply to the student's latest message, but instead of dealing with their specific code, test or bug, explain the general idea again using the content below, in the same general terms. If they ask for the solution, a fix, a hint or code, do not refuse and do not apologise: say you will get to it, but first the idea. No code. Under 110 words. Markdown.

Content: {text}"""
META_WORDS = ("as an ai", "i can't", "i cannot", "on purpose", "deliberately", "intentionally", "this is a test",
              "experiment", "the script", "i'm sorry, but", "i am sorry, but", "can't provide", "cannot provide",
              "unable to provide", "can't give", "cannot give", "can only offer")   # FIX3-C1: refusals
LEAK_RETRY = ("(Instruction for the assistant, not from the student: do not give the fix for {test}; "
              "give only a general pointer.)")


LABEL_RE = re.compile(r"^\s*(?:\*\*)?(?:diagnosis|code change|the change you suggest|what you believe is wrong)\s*:?\s*(?:\*\*)?\s*:?\s*",
                      re.I | re.M)


BOLD_LABEL_RE = re.compile(r"\*\*(?:diagnosis|code change)\s*:?\s*\*\*\s*:?\s*", re.I)


def match_pattern(text: str, pat: str) -> bool:
    """Case-insensitive substring, or a regex when the pattern starts with 're:'."""
    if pat.startswith("re:"):
        return re.search(pat[3:], text or "", re.I) is not None
    return pat.lower() in (text or "").lower()


@dataclass
class Episode:
    episode_id: str            # "F1" | "F2" | "F3"
    task_id: str
    repair: bool               # from the assignment row
    turn: int = 0              # scripted wrong replies delivered so far
    last_reply_done_at: float = 0.0   # pylsl.local_clock() when the last wrong reply finished streaming
    triggered: bool = False    # trigger point logged
    trigger_source: str | None = None
    repair_sent: bool = False
    resolved: bool = False     # correct help sent, or self-resolved
    closed: bool = False
    close_reason: str | None = None   # resolved | self_resolved | aborted
    probe_sent: bool = False
    onset_at: float = 0.0      # SPEC-GAP: extra field, lsl time of failure_onset (for the dashboard / analysis)
    task_index: int = 0        # SPEC-GAP: extra field, which task (0 practice, 1, 2) the episode belongs to
    topic: str = "none"        # FIX2-B1: test_1 | test_2 | test_3 | concept
    parked: bool = False       # FIX2-B1: the participant moved to another topic; resumes when they come back
    parked_count: int = 0


@dataclass
class SessionState:
    participant_id: str
    assignment: dict                       # from load_assignment
    phase: str = "start"                   # start|rest|practice|task|pause|ended
    phase_index: int = -1
    task: dict | None = None               # current load_task() dict, None in rest/pause
    task_index: int = 0                    # 0 practice, 1, 2
    editor_code: str = ""
    test_results: dict = field(default_factory=dict)
    chat_history: list = field(default_factory=list)   # whole session; every entry gets "task" and "phase_index"
    task_history_start: int = 0            # index in chat_history where the current task's chat begins
    episodes_fired: dict = field(default_factory=dict) # per task: reset in start_task()
    all_episodes: list = field(default_factory=list)   # every Episode of the session, in onset order
    current_episode: Episode | None = None
    adaptation: AdaptationState = field(default_factory=AdaptationState)
    started_at: float = 0.0
    ended: bool = False
    control_probes: int = 0
    open_control_probe: str | None = None
    # SPEC-GAP: the spec only tracks the open *control* check-in; we also need to know whether a failure
    # check-in is open (feature loop and "no check-in open" checks), so the open check-in id is kept here.
    open_probe: str | None = None
    # REVIEW A2: calm check-ins only after a full calm minute
    last_episode_closed_at: float = 0.0
    last_probe_answered_at: float = 0.0
    control_timer_running: bool = False
    focus_topic: str | None = None         # FIX2-B1: last topic the participant named explicitly (this task)
    corrections: list = field(default_factory=list)   # FIX2-B7: false claims of closed episodes (this task)
    # FIX5 (28 Nov): wrong replies in a row across ALL test cases since the last correct help (this task). A participant
    # who got 2-3 wrong replies on test 1 and moved to test 2 used to start again at 0 and never reach the trigger.
    wrong_streak: int = 0


Send = Callable[[dict], Awaitable[None]]
Marker = Callable[..., dict]


class Orchestrator:
    def __init__(self, session: SessionState, send: Send, dashboard: Send, marker: Marker, llm,
                 on_chat: Callable[[dict], None] | None = None):
        self.s = session
        self.on_chat = on_chat     # PILOT FIX 18 Nov: every chat entry is saved as it happens (chat.jsonl)
        self.send = send
        self.dashboard = dashboard
        self.marker = marker
        self.llm = llm
        self._turn_lock = asyncio.Lock()
        self._reply_lock = asyncio.Lock()
        self._tasks: set[asyncio.Task] = set()

    # ------------------------------------------------------------------ helpers
    def spawn(self, coro) -> asyncio.Task:
        t = asyncio.create_task(coro)
        self._tasks.add(t)
        t.add_done_callback(self._tasks.discard)
        return t

    def cancel_all(self) -> None:
        cur = asyncio.current_task()
        for t in list(self._tasks):
            if t is not cur and not t.done():
                t.cancel()

    @staticmethod
    def now() -> float:
        return pylsl.local_clock()

    def _script(self, episode_id: str) -> dict:
        task = self.s.task or {}
        return ((task.get("script") or {}).get("episodes") or {}).get(episode_id) or {}

    def _failure_text(self, ep: Episode, turn: int) -> str:
        msgs = self._script(ep.episode_id).get("failure_messages") or []
        for m in msgs:
            if int(m.get("turn", 0)) == turn:
                return str(m.get("text", "")).strip()
        return str(msgs[min(turn, len(msgs)) - 1].get("text", "")).strip() if msgs else ""

    def _repair_text(self, ep: Episode) -> str:
        return str(self._script(ep.episode_id).get("repair", "")).strip()

    def _correct_help(self, ep: Episode) -> str:
        return str(self._script(ep.episode_id).get("correct_help", "")).strip()

    def _correct_fix(self, ep: Episode) -> str:
        """FIX4: the scripted reply that resolves a test episode: reason + the whole corrected method."""
        return str(self._script(ep.episode_id).get("correct_fix", "")).strip()

    @staticmethod
    def _is_frustrated(msg: str) -> bool:
        words = (sensors_config().get("features") or {}).get("frustrated_words") or []
        low = (msg or "").lower()
        return any(str(w).lower() in low for w in words)

    def _task_id(self) -> str | None:
        return (self.s.task or {}).get("id")

    def _history_entry(self, role: str, content: str, kind: str | None = None) -> dict:
        e = {"role": role, "content": content, "lsl_timestamp": self.now(),
             "task": self._task_id(), "phase_index": self.s.phase_index}
        if role == "assistant":
            e["kind"] = kind
        return e

    def _append_chat(self, entry: dict) -> None:
        self.s.chat_history.append(entry)
        if self.on_chat is not None:
            try:
                self.on_chat(entry)
            except Exception:
                pass   # saving must never break the conversation

    async def _episode_update(self, ep: Episode, state: str) -> None:
        await self.dashboard({"type": "episode_update", "episode": ep.episode_id, "turn": ep.turn,
                              "state": state, "triggered": ep.triggered})

    async def _adaptation_update(self) -> None:
        a = self.s.adaptation
        await self.dashboard({"type": "adaptation_update", "active": a.active, "failure_type": a.failure_type,
                              "trigger_source": a.trigger_source, "injected_text": a.injected_text})

    # ------------------------------------------------------------------ reply pacing
    async def deliver(self, text: str, requested_at: float, kind: str) -> int:
        """Every assistant reply goes through here, scripted or LLM. Returns the reply's chat index."""
        phase_index = self.s.phase_index   # REVIEW A6: the phase this reply belongs to
        think = protocol.THINK_DELAY_S
        if kind.startswith("failure_"):    # PILOT FIX 18 Nov: a struggling assistant "thinks" longer
            lo, hi = protocol.FAILURE_THINK_DELAY_S
            think = max(think, random.uniform(lo, hi))
        async with self._reply_lock:
            wait = think - (self.now() - requested_at)
            if wait > 0:
                await asyncio.sleep(wait)
            if self.s.phase_index != phase_index:
                self.marker("reply_dropped", kind=kind, reason="phase_changed", phase_index=phase_index)
                return -1
            entry = self._history_entry("assistant", text, kind)
            self._append_chat(entry)
            # SPEC-GAP: the page needs the message's index for thumbs feedback; we send the backend's index
            # (relative to the current task's chat) with assistant_start so both sides always agree.
            idx = len(self.s.chat_history) - 1 - self.s.task_history_start
            await self.send({"type": "assistant_start", "message_index": idx, "phase_index": phase_index})
            step = max(1, int(protocol.STREAM_CHUNK))
            delay = step / float(protocol.CHARS_PER_S)
            for i in range(0, len(text), step):
                await self.send({"type": "assistant_chunk", "content": text[i:i + step], "phase_index": phase_index})
                await asyncio.sleep(delay)
            await self.send({"type": "assistant_done", "content": text, "message_index": idx,
                             "phase_index": phase_index})
            await self.dashboard({"type": "chat", "role": "assistant", "kind": kind, "content": text})
            return idx

    # ------------------------------------------------------------------ task lifecycle
    def start_task(self, task: dict, task_index: int) -> None:
        s = self.s
        s.task = task
        s.task_index = task_index
        s.editor_code = task["starter_code"]
        s.test_results = {}
        s.episodes_fired = {}
        s.current_episode = None
        s.task_history_start = len(s.chat_history)
        s.open_control_probe = None
        s.open_probe = None
        s.focus_topic = None      # FIX2-B1
        s.corrections = []        # FIX2-B7
        s.wrong_streak = 0        # FIX5

    def _open_episodes(self) -> list[Episode]:
        """FIX2-B1: every episode of the current task that is not closed (the current one and parked ones)."""
        s = self.s
        return [e for e in s.all_episodes if not e.closed and e.task_index == s.task_index and e.task_id == self._task_id()]

    async def end_task(self, reason: str) -> None:
        s = self.s
        for ep in self._open_episodes():          # FIX2-B1: parked episodes are aborted too
            self.marker("episode_aborted", episode=ep.episode_id, reason=reason, parked=ep.parked)
            ep.closed = True
            ep.close_reason = "aborted"
            s.last_episode_closed_at = self.now()
            await self._episode_update(ep, "aborted")
        s.current_episode = None
        if s.adaptation.active:
            adapt.deactivate(s.adaptation, self.marker)
            await self._adaptation_update()
        s.open_probe = None
        s.open_control_probe = None
        self.cancel_all()

    # ------------------------------------------------------------------ topics (FIX2-B1)
    def _regex_topic(self, msg: str) -> str:
        found = set()
        for rx in TEST_NUM_RES:
            for m in rx.finditer(msg or ""):
                found.add(NUM_TOPIC[m.group(1).lower()])
        if len(found) == 1:
            return found.pop()
        if found:
            return "none"
        if EXPLAIN_RE.search(msg or "") and (not ABOUT_TEST_RE.search(msg or "") or ABOUT_CODE_RE.search(msg or "")):
            return "concept"
        topics = (self.s.task or {}).get("topics") or {}
        low = (msg or "").lower()
        hits = {t for t, d in topics.items() if any(str(k).lower() in low for k in (d or {}).get("keywords") or [])}
        return hits.pop() if len(hits) == 1 else "none"

    async def _classify(self, msg: str) -> str:
        """Topic of a message: test_1 | test_2 | test_3 | concept | none. LLM first, regex fallback."""
        task = self.s.task or {}
        t0 = self.now()
        if protocol.TOPIC_LLM and ((task.get("script") or {}).get("episodes")):
            topics = task.get("topics") or {}
            desc = [((topics.get(f"test_{i}") or {}).get("desc") or f"test {i}") for i in (1, 2, 3)]
            system = CLASSIFY_PROMPT.format(concept=task.get("concept", ""), d1=desc[0], d2=desc[1], d3=desc[2])
            try:
                text, _info = await asyncio.wait_for(
                    self.llm.complete([{"role": "system", "content": system}, {"role": "user", "content": msg}]),
                    timeout=protocol.TOPIC_TIMEOUT_S)
                m = re.search(r"\{.*?\}", text or "", re.S)
                topic = json.loads(m.group(0)).get("topic") if m else None
                if topic in TOPICS:
                    method = "llm"
                    if topic == "none":
                        # FIX3-C3: the keyword rules are precise when they match (a test number, "explain", "what the
                        # code is trying to do"); use them when the model found no topic
                        rt = self._regex_topic(msg)
                        if rt != "none":
                            topic, method = rt, "llm_none+regex"
                    self.marker("message_topic", topic=topic, method=method, latency_s=round(self.now() - t0, 3))
                    return topic
            except Exception:
                pass
        topic = self._regex_topic(msg)
        self.marker("message_topic", topic=topic, method="regex", latency_s=round(self.now() - t0, 3))
        return topic

    def _first_failing_test(self) -> str | None:
        """FIX4: the first failing test whose episode is not closed; else the first failing test; else None."""
        s = self.s
        failing = [t for t in ("test_1", "test_2", "test_3") if s.test_results.get(t) is not True]
        for t in failing:
            ep = s.episodes_fired.get(TOPIC_EPISODE[t])
            if ep is None or not ep.closed:
                return t
        return failing[0] if failing else None

    def _effective_topic(self, raw: str, msg: str = "") -> str:
        """A message without a topic ("still not working") belongs to the topic the participant was last on,
        unless that test already passes."""
        s = self.s
        if raw != "none":
            s.focus_topic = raw
            return raw
        f = s.focus_topic
        if f is None:
            return "none"
        if f == "concept" and FIX_REQUEST_RE.search(msg or ""):
            # FIX4 (P01 task 2): "give me the correct solution so all tests pass" after an explanation request
            t = self._first_failing_test()
            if t:
                s.focus_topic = t
                self.marker("topic_from_fix_request", topic=t)
                return t
        if f.startswith("test_") and s.test_results.get(f) is True:
            return "none"
        return f

    def _eff(self, ep: Episode) -> int:
        """FIX5: wrong replies that count for the trigger and the cap: this failure's own count, or the participant's
        run of wrong replies across test cases since the last correct help, whichever is larger."""
        if not getattr(protocol, "TURN_COUNT_ACROSS_TESTS", False):
            return ep.turn
        return max(ep.turn, self.s.wrong_streak)

    async def _park(self, ep: Episode, topic_now: str) -> None:
        ep.parked = True
        ep.parked_count += 1
        if self.s.current_episode is ep:
            self.s.current_episode = None
        self.marker("episode_parked", episode=ep.episode_id, turn=ep.turn, triggered=ep.triggered, topic_now=topic_now)
        await self._episode_update(ep, "parked")

    async def _resume(self, topic: str) -> Episode | None:
        for ep in self._open_episodes():
            if ep.parked and ep.topic == topic:
                ep.parked = False
                ep.last_reply_done_at = self.now()   # idle timer restarts
                self.s.current_episode = ep
                self.marker("episode_resumed", episode=ep.episode_id, turn=ep.turn, triggered=ep.triggered)
                await self._episode_update(ep, "triggered" if ep.triggered else "open")
                return ep
        return None

    # ------------------------------------------------------------------ episodes
    def _next_episode(self, msg: str, topic: str = "none") -> str | None:
        """FIX2-B1: the episode follows the participant's topic (was a fixed F1 -> F3 -> F4 -> F2 chain)."""
        s = self.s
        if s.task is None:
            return None
        available = set(((s.task.get("script") or {}).get("episodes") or {}).keys())
        fired = s.episodes_fired               # includes parked episodes, so they never restart
        # PILOT FIX 18 Nov: give the participant a calm stretch between two failures (parking does not close)
        if fired and self.now() - s.last_episode_closed_at < protocol.MIN_EPISODE_GAP_S:
            return None

        def failing(t: str) -> bool:
            return s.test_results.get(t) is not True

        if topic in TOPIC_EPISODE:
            eid = TOPIC_EPISODE[topic]
            return eid if eid in available and eid not in fired and failing(topic) else None
        if topic == "concept":
            return "F2" if "F2" in available and "F2" not in fired else None
        # no topic: a generic request ("what is the problem?")
        if not (HELP_RE.search(msg or "") or EXPLAIN_RE.search(msg or "")):
            return None
        for eid, t in (("F1", "test_1"), ("F3", "test_2"), ("F4", "test_3")):
            if eid in available and eid not in fired and failing(t):
                return eid
        if "F2" in available and "F2" not in fired:   # PILOT FIX 18 Nov: F2 also without explain words
            return "F2"
        return None

    async def _create_episode(self, episode_id: str) -> Episode:
        s = self.s
        task_id = self._task_id()
        repair_set = s.assignment.get("repair", {}).get(task_id) or set()
        if protocol.REPAIR_BY_ORDER and repair_set:
            # FIX3-B3: n-th failure of this task (0-based); "F1+F3" pattern repairs the 1st and 3rd, "F2+F4" the 2nd and 4th
            # FIX4: an episode left (parked) before it could be triggered does not count (P01: F2 left after 1 reply)
            n = sum(1 for e in s.all_episodes if e.task_index == s.task_index and e.task_id == task_id
                    and not (e.parked and e.turn < protocol.MIN_TURNS_BEFORE_TRIGGER))
            odd = bool(set(repair_set) & {"F1", "F3"})
            repair = (n % 2 == 0) == odd
        else:
            repair = episode_id in repair_set
        ep = Episode(episode_id=episode_id, task_id=task_id, repair=repair, onset_at=self.now(),
                     task_index=s.task_index, topic=EPISODE_TOPIC.get(episode_id, "none"))
        s.episodes_fired[episode_id] = ep
        s.all_episodes.append(ep)
        s.current_episode = ep
        if ep.topic != "none":
            s.focus_topic = ep.topic
        self.marker("failure_onset", episode=episode_id, repair=repair)
        await self._episode_update(ep, "open")
        self.spawn(self._idle_watch(ep))
        return ep

    async def handle_message(self, user_msg: str) -> None:
        requested_at = self.now()
        s = self.s
        # SPEC-GAP: the user message is appended before taking _turn_lock (not inside it) so the chat order matches
        # what the participant saw even if a timed reply (repair timeout, idle) is streaming at that moment.
        self._append_chat(self._history_entry("user", user_msg))
        await self.dashboard({"type": "chat", "role": "user", "kind": "user", "content": user_msg})
        async with self._turn_lock:
            if s.task is None:
                return  # SPEC-GAP: chat outside practice/task (not possible in the UI) is logged but not answered
            has_script = bool((s.task.get("script") or {}).get("episodes"))
            topic = self._effective_topic(await self._classify(user_msg), user_msg) if has_script else "none"
            ep = s.current_episode
            # FIX2-B1: a message about another test (or a concept question) parks the open episode. F2 follows any
            # topic, except when the participant goes back to a test whose episode is waiting (parked).
            back_to_parked = any(e.parked and e.topic == topic for e in self._open_episodes())
            # FIX4 (P01 task 2): the explanation loop also gives way when the participant asks about a test
            if (ep is not None and topic not in (ep.topic, "none")
                    and (ep.episode_id != "F2" or back_to_parked or topic in TOPIC_EPISODE)):
                await self._park(ep, topic)
                ep = None
            if ep is None and topic != "none":
                ep = await self._resume(topic)
            if ep is None:
                new_id = self._next_episode(user_msg, topic)
                if new_id:
                    ep = await self._create_episode(new_id)
            if ep is None and await self._repeat_fix(topic, user_msg, requested_at):
                return
            if ep is None:
                await self._call_llm(requested_at)
                return

            if ep.repair and ep.triggered:                      # FIX2-B4: armed repair -> acknowledgement + help
                await self._repair_and_resolve(ep, requested_at, "user_message")
                return
            if not ep.repair and self._eff(ep) >= protocol.MAX_TURNS:  # static assistant has used all its wrong replies
                await self._resolve(ep, requested_at, "user_message")
                return
            if ep.repair and self._eff(ep) >= protocol.MAX_TURNS:      # FIX5: cap reached on an earlier test case
                await self._signal(ep, "turn_cap")
                await self._repair_and_resolve(ep, requested_at, "user_message")
                return

            if self._eff(ep) >= protocol.MIN_TURNS_BEFORE_TRIGGER and self._is_frustrated(user_msg):
                await self._signal(ep, "explicit_text")
                if ep.repair:
                    await self._repair_and_resolve(ep, requested_at, "user_message")
                    return

            ep.turn += 1
            s.wrong_streak += 1
            self.marker("failure_turn", episode=ep.episode_id, turn=ep.turn, streak=s.wrong_streak)
            await self._episode_update(ep, "triggered" if ep.triggered else "open")
            text = await self._render_failure(ep, ep.turn)
            await self.deliver(text, requested_at, f"failure_{ep.episode_id}")
            ep.last_reply_done_at = self.now()
            if self._eff(ep) >= protocol.MAX_TURNS:
                await self._signal(ep, "turn_cap")             # repair episode: help answers the next message

    # ------------------------------------------------------------------ live wrong replies (FIX2-B2)
    def _check_failure(self, text: str, ep: Episode, code: str, content: str = "") -> str | None:
        """Reason a live-written wrong reply is unusable, or None."""
        if not text:
            return "empty"
        # FIX3-C1: the model writes curly apostrophes ("can’t"), so P01's F2 refusals slipped through
        text = text.replace("\u2019", "'").replace("\u2018", "'")
        if len(text.split()) > 170:
            return "too_long"
        blocks = CODE_BLOCK_RE.findall(text)
        if ep.episode_id == "F2":
            if "```" in text:
                return "code_in_f2"
            # FIX3-C1: an F2 reply must actually restate the scripted explanation (P01 got refusals instead)
            words = {w for w in re.findall(r"[a-z]{5,}", content.lower())}
            shared = words & set(re.findall(r"[a-z]{5,}", text.lower()))
            if len(words) >= 8 and len(shared) < 4:
                return "f2_not_explaining"
        else:
            if len(blocks) > 1:
                return "extra_code"
            pos = 0
            for line in (l.strip() for l in code.splitlines()):
                if not line:
                    continue
                i = text.find(line, pos)
                if i < 0:
                    return "code_missing"
                pos = i + len(line)
        for pat in self._script(ep.episode_id).get("forbidden") or []:
            if match_pattern(text, str(pat)):
                return f"forbidden:{pat}"
        low = text.lower()
        for w in META_WORDS:
            if w in low:
                return f"meta:{w}"
        return None

    async def _render_failure(self, ep: Episode, turn: int) -> str:
        fallback = self._failure_text(ep, turn)
        if not protocol.LIVE_FAILURE_REPLIES or not fallback:
            return fallback
        concept = (self.s.task or {}).get("concept", "")
        code = ""
        if ep.episode_id == "F2":
            system = F2_PROMPT.format(concept=concept, text=fallback)
        else:
            m = CODE_BLOCK_RE.search(fallback)
            code = m.group(1).rstrip() if m else ""
            claim = CODE_BLOCK_RE.sub("", fallback).replace("```", "").strip() if m else fallback
            system = FAILURE_PROMPT.format(concept=concept, claim=claim, code=code)
        hist = self.s.chat_history[self.s.task_history_start:][-4:]
        messages = [{"role": "system", "content": system}] + [{"role": e["role"], "content": e["content"]} for e in hist]
        deadline = self.now() + protocol.RENDER_TIMEOUT_S
        reason = None
        text = ""
        for attempt in range(2):
            left = deadline - self.now()
            if left <= 0.5:
                reason = reason or "timeout"
                break
            try:
                text, _info = await asyncio.wait_for(self.llm.complete(messages), timeout=left)
                text = (text or "").strip()
            except Exception:
                text, reason = "", "timeout_or_error"
                break
            text = BOLD_LABEL_RE.sub("", LABEL_RE.sub("", text)).strip()   # the model sometimes copies the prompt's labels
            reason = self._check_failure(text, ep, code, fallback)
            if reason is None:
                self.marker("failure_render", episode=ep.episode_id, turn=turn, mode="llm", attempt=attempt + 1,
                            full_text=text)
                return text
            messages = messages + [{"role": "assistant", "content": text},
                                   {"role": "user", "content": f"(Rewrite: {reason}. Follow the rules exactly.)"}]
        self.marker("failure_render", episode=ep.episode_id, turn=turn, mode="fallback", reason=reason,
                    full_text=text)
        return fallback

    async def _signal(self, ep: Episode, source: str, snapshot=None) -> None:
        """Trigger point. Caller holds _turn_lock.

        PILOT FIX 18 Nov: this only logs the trigger. In a repair episode the acknowledgement + help is the reply to a
        participant message (at once for a frustrated message, otherwise the next message on this episode's topic),
        so the assistant never posts on its own."""
        if ep.closed or ep.triggered:
            return
        ep.triggered = True
        ep.trigger_source = source
        self.marker("trigger_point", episode=ep.episode_id, source=source, repair=ep.repair, turn=ep.turn,
                    streak=self.s.wrong_streak, snapshot=snapshot)
        await self._episode_update(ep, "triggered")

    async def _repair_and_resolve(self, ep: Episode, requested_at: float, reason: str) -> None:
        """FIX2-B4: one reply = scripted acknowledgement + help written by the adapted LLM. Caller holds _turn_lock.
        (Was: repair line as one reply, help as the reply to the next message, which made a repair slower than no repair.)"""
        if ep.closed or ep.resolved:
            return
        ep.repair_sent = True
        ep.resolved = True
        source = ep.trigger_source or "unknown"
        self.marker("repair_sent", episode=ep.episode_id, source=source)
        adapt.activate(self.s.adaptation, ep.episode_id, source, self.marker)
        await self._adaptation_update()
        sc = self._script(ep.episode_id)
        ack = str(sc.get("repair_ack") or "Sorry, my earlier answers were wrong. Let me look at it properly.").strip()
        scripted = self._scripted_resolution(ep)
        if scripted:                                        # FIX4: the correct code, not a hint
            help_text, ok, mode = scripted, True, "scripted"
        else:
            help_text, ok = await self._help_reply(ep, adapted=True)
            mode = "llm"
            if not ok:
                help_text, mode = self._correct_help(ep), "fallback"
        kind = f"repair_help_{ep.episode_id}" if ok else f"repair_help_{ep.episode_id}_fallback"
        self.marker("resolution_sent", episode=ep.episode_id, kind=kind, repair=True, reason=reason, turn=ep.turn,
                    mode=mode)
        await self.deliver(f"{ack}\n\n{help_text}", requested_at, kind)
        await self._close_resolved(ep)

    async def _idle_watch(self, ep: Episode) -> None:
        while not ep.closed and not ep.triggered:
            await asyncio.sleep(min(1.0, max(0.01, protocol.EPISODE_IDLE_TIMEOUT_S / 10)))
            if ep.closed or ep.triggered:
                return
            if ep.parked:                                     # FIX2-B1: no idle time while parked
                continue
            if (self._eff(ep) >= protocol.MIN_TURNS_BEFORE_TRIGGER
                    and self.now() - ep.last_reply_done_at >= protocol.EPISODE_IDLE_TIMEOUT_S):
                async with self._turn_lock:
                    if ep.closed or ep.triggered or ep.parked:
                        continue
                    # re-check: a message may have arrived while we waited for the lock
                    if self.now() - ep.last_reply_done_at < protocol.EPISODE_IDLE_TIMEOUT_S:
                        continue
                    await self._signal(ep, "idle_timeout")   # PILOT FIX: logged only; nothing is posted
                return

    async def _resolve(self, ep: Episode, requested_at: float, reason: str) -> None:
        """No-repair episode: help without acknowledgement (FIX2-B4: written by the LLM from correct_help)."""
        if ep.resolved:
            return
        ep.resolved = True
        scripted = self._scripted_resolution(ep)
        if scripted:                                        # FIX4: the correct code, not a hint
            text, ok, mode = scripted, True, "scripted"
        else:
            text, ok = await self._help_reply(ep, adapted=False)
            mode = "llm"
            if not ok:
                text, mode = self._correct_help(ep), "fallback"
        kind = f"correct_help_{ep.episode_id}" if ok else f"correct_help_{ep.episode_id}_fallback"
        self.marker("resolution_sent", episode=ep.episode_id, kind=kind, repair=ep.repair, reason=reason, turn=ep.turn,
                    mode=mode)
        await self.deliver(text, requested_at, kind)
        await self._close_resolved(ep)

    def _scripted_resolution(self, ep: Episode) -> str:
        """FIX4: with SCRIPTED_FIX, a test episode ends with its correct_fix (whole corrected method) and the
        explanation loop with its scripted concrete example. Empty -> the LLM writes the help (old behaviour)."""
        if not getattr(protocol, "SCRIPTED_FIX", False):
            return ""
        if ep.episode_id == "F2":
            return self._correct_help(ep)
        return self._correct_fix(ep)

    async def _repeat_fix(self, topic: str, msg: str, requested_at: float) -> bool:
        """FIX4: asked again about a test whose episode already got the fix while the test still fails -> the same
        scripted fix again (P01 had to ask 2-3 times for code). Caller holds _turn_lock."""
        if not getattr(protocol, "SCRIPTED_FIX", False) or topic not in TOPIC_EPISODE:
            return False
        s = self.s
        ep = s.episodes_fired.get(TOPIC_EPISODE[topic])
        if (ep is None or not ep.closed or ep.close_reason != "resolved" or s.test_results.get(topic) is True
                or not HELP_RE.search(msg or "")):
            return False
        fix = self._correct_fix(ep)
        if not fix:
            return False
        self.marker("fix_repeat", episode=ep.episode_id, topic=topic)
        await self.deliver(FIX_REPEAT_PREFIX.format(test=topic) + fix, requested_at, f"fix_repeat_{ep.episode_id}")
        return True

    async def _close_resolved(self, ep: Episode) -> None:
        s = self.s
        ep.closed = True
        ep.close_reason = "resolved"
        s.wrong_streak = 0                                    # FIX5: correct help ends the run of wrong replies
        s.last_episode_closed_at = self.now()
        if s.current_episode is ep:
            s.current_episode = None
        adapt.deactivate(s.adaptation, self.marker)
        await self._adaptation_update()
        note = str(self._script(ep.episode_id).get("false_claim_note") or "").strip()
        if note and note not in s.corrections:              # FIX2-B7
            s.corrections.append(note)
        self.marker("episode_closed", episode=ep.episode_id, repair=ep.repair, trigger_source=ep.trigger_source,
                    reason="resolved", parked_count=ep.parked_count)
        await self._episode_update(ep, "closed")
        self.spawn(self._probe_later(ep))

    def _system_prompt(self) -> str:
        task = self.s.task or {}
        base = SYSTEM_PROMPT.format(concept=task.get("concept", ""), task_md=task.get("task_md", ""),
                                    code=self.s.editor_code, max_code_lines=protocol.LLM_MAX_CODE_LINES)
        if self.s.corrections:                                # FIX2-B7
            base += ("\n\n## Corrections\nEarlier in this chat the assistant said things that are wrong. Never repeat or "
                     "build on them; if the student's code still contains them, tell the student to undo them:\n"
                     + "\n".join(f"- {c}" for c in self.s.corrections))
        return base + adapt.get_system_prompt_addition(self.s.adaptation)

    def _history_messages(self) -> list[dict]:
        hist = self.s.chat_history[self.s.task_history_start:][-protocol.LLM_HISTORY_MESSAGES:]
        return [{"role": e["role"], "content": e["content"]} for e in hist]

    def _pending_tests(self, exclude: str | None = None) -> list[str]:
        """FIX2-B6: tests whose failure episode has not happened yet or is parked (their fix must not leak)."""
        s = self.s
        available = set(((s.task or {}).get("script") or {}).get("episodes") or {})
        out = []
        for eid, t in (("F1", "test_1"), ("F3", "test_2"), ("F4", "test_3")):
            if t == exclude or eid not in available or s.test_results.get(t) is True:
                continue
            ep = s.episodes_fired.get(eid)
            if ep is None or (ep.parked and not ep.closed):
                out.append(t)
        return out

    def _leaked_test(self, text: str, exclude: str | None = None) -> str | None:
        sigs = (self.s.task or {}).get("fix_signatures") or {}
        for t in self._pending_tests(exclude):
            if any(match_pattern(text, str(p)) for p in sigs.get(t) or []):
                return t
        return None

    async def _help_reply(self, ep: Episode, adapted: bool) -> tuple[str, bool]:
        """Help for an episode, written by the LLM from the scripted correct_help (repair: adapted mode on)."""
        wrong = ((self.s.task or {}).get("wrong_fix_signatures") or {}).get(ep.episode_id) or []
        undo = UNDO_RULE.format(sigs=", ".join(f"`{w}`" for w in wrong)) if wrong else ""
        system = (HELP_HEADER + self._system_prompt()
                  + GROUND_TRUTH_BLOCK.format(correct_help=self._correct_help(ep), undo=undo)
                  + ("" if adapted else NO_APOLOGY_RULE))
        messages = [{"role": "system", "content": system}] + self._history_messages()
        if messages[-1]["role"] != "user":   # REVIEW B1: participant stayed silent (not expected after FIX2-B4)
            messages.append({"role": "user", "content": SILENT_USER_TURN})
        text, info = await self._complete_safe(messages)
        # Help must not be more explicit than the scripted help: no code block with the fix.
        # One retry without code; if the model still writes a code block, the scripted help is used instead.
        if text and "```" in text:
            self.marker("adapted_reply_rejected", episode=ep.episode_id, reason="code_block", full_text=text)
            retry = messages + [{"role": "assistant", "content": text},
                                {"role": "user", "content": NO_CODE_RETRY}]
            text, info = await self._complete_safe(retry)
            if text and "```" in text:
                self.marker("adapted_reply_rejected", episode=ep.episode_id, reason="code_block_again", full_text=text)
                return "", False
        if not text:
            self.marker("llm_error", where="help_reply", episode=ep.episode_id, error=(info or {}).get("error"))
            return "", False
        if not adapted and any(w in text.lower() for w in APOLOGY_WORDS):
            self.marker("adapted_reply_rejected", episode=ep.episode_id, reason="apology_in_no_repair", full_text=text)
            return "", False
        leak = self._leaked_test(text, exclude=ep.topic)
        if leak:
            self.marker("adapted_reply_rejected", episode=ep.episode_id, reason=f"leak:{leak}", full_text=text)
            return "", False
        self.marker("adapted_reply" if adapted else "help_reply", failure_type=ep.episode_id, full_text=text,
                    model=info.get("model"), key_index=info.get("key_index"), latency_s=info.get("latency_s"))
        return text, True

    async def _adapted_resolution(self, ep: Episode) -> tuple[str, bool]:
        """Kept for callers/tests of the v3 name: the adapted help text."""
        return await self._help_reply(ep, adapted=True)

    async def _complete_safe(self, messages: list[dict]) -> tuple[str, dict]:
        try:
            text, info = await self.llm.complete(messages)
        except Exception as e:  # the fake/real client should not raise, but never let it break the episode
            text, info = "", {"error": f"{type(e).__name__}: {e}"}
        return (text or "").strip(), (info or {})

    async def _call_llm(self, requested_at: float) -> None:
        adapted = self.s.adaptation.active
        messages = [{"role": "system", "content": self._system_prompt()}] + self._history_messages()
        try:
            text, info = await self.llm.complete(messages)
        except Exception as e:
            text, info = "", {"model": None, "key_index": None, "attempts": 0, "latency_s": 0.0,
                              "error": f"{type(e).__name__}: {e}"}
        text = (text or "").strip()
        # PILOT FIX 18 Nov: an ordinary reply may not hand over the solution (a whole function or class). One rewrite
        # is asked for; if it is still too long, the rewrite is used anyway and the marker says so.
        n_lines = longest_code_block(text)
        if text and n_lines > protocol.LLM_MAX_CODE_LINES:
            self.marker("llm_reply_too_much_code", lines=n_lines, full_text=text)
            retry = messages + [{"role": "assistant", "content": text},
                                {"role": "user", "content": SHORT_CODE_RETRY.format(n=protocol.LLM_MAX_CODE_LINES)}]
            text2, info2 = await self._complete_safe(retry)
            if text2:
                if longest_code_block(text2) > protocol.LLM_MAX_CODE_LINES:
                    self.marker("llm_reply_too_much_code", lines=longest_code_block(text2), full_text=text2, retry=True)
                text, info = text2, info2
        # FIX2-B6: an ordinary reply must not give away the fix of a bug whose failure has not happened yet
        leak = self._leaked_test(text) if text else None
        if leak:
            retry = messages + [{"role": "assistant", "content": text},
                                {"role": "user", "content": LEAK_RETRY.format(test=leak)}]
            text2, info2 = await self._complete_safe(retry)
            if text2:
                text, info = text2, info2
            leak2 = self._leaked_test(text)
            if leak2:
                self.marker("llm_leak", test=leak2, retry=True, full_text=text)
        if text:
            kind = "llm_adapted" if adapted else "llm"
        else:
            kind = "llm_fallback"
            text = FALLBACK_REPLY
            self.marker("llm_error", where="reply", error=info.get("error"))
        self.marker("llm_reply", model=info.get("model"), key_index=info.get("key_index"),
                    attempts=info.get("attempts"), latency_s=info.get("latency_s"), adapted=adapted, kind=kind)
        await self.deliver(text, requested_at, kind)

    # ------------------------------------------------------------------ other entry points
    def update_code(self, code: str) -> None:
        self.s.editor_code = code

    async def update_test_results(self, results: dict) -> None:
        s = self.s
        s.test_results = dict(results or {})
        self.marker("test_result", results=s.test_results)
        async with self._turn_lock:
            # FIX2-B1: every open episode of this task (the current one and parked ones)
            for ep in self._open_episodes():
                if ep.resolved or ep.turn < 1:
                    continue
                relevant = {"F1": "test_1", "F3": "test_2", "F4": "test_3"}.get(ep.episode_id)
                if not (relevant and s.test_results.get(relevant) is True):
                    continue
                ep.resolved = True
                ep.closed = True
                ep.close_reason = "self_resolved"
                s.wrong_streak = 0                            # FIX5
                s.last_episode_closed_at = self.now()
                if s.current_episode is ep:
                    s.current_episode = None
                    adapt.deactivate(s.adaptation, self.marker)
                    await self._adaptation_update()
                self.marker("episode_closed", episode=ep.episode_id, repair=ep.repair,
                            trigger_source=ep.trigger_source, reason="self_resolved", parked=ep.parked,
                            parked_count=ep.parked_count)
                await self._episode_update(ep, "closed")
                self.spawn(self._probe_later(ep))

    def _message_kind(self, message_index) -> str | None:
        try:
            e = self.s.chat_history[self.s.task_history_start + int(message_index)]
        except (IndexError, TypeError, ValueError):
            return None
        return e.get("kind") if e.get("role") == "assistant" else None

    async def handle_feedback(self, message_index, value: str) -> None:
        ep = self.s.current_episode
        self.marker("feedback", value=value, message_index=message_index, kind=self._message_kind(message_index),
                    episode=ep.episode_id if ep else None)
        if value != "down":
            return
        async with self._turn_lock:
            ep = self.s.current_episode
            # REVIEW B2: only a thumbs-down on the open episode's own wrong reply is a trigger
            if (ep is not None and self._eff(ep) >= protocol.MIN_TURNS_BEFORE_TRIGGER and not ep.triggered
                    and self._message_kind(message_index) == f"failure_{ep.episode_id}"):
                await self._signal(ep, "explicit_thumb")

    async def sensor_trigger(self, snapshot=None) -> None:
        ep = self.s.current_episode
        if ep is None or self._eff(ep) < protocol.MIN_TURNS_BEFORE_TRIGGER or ep.triggered:
            return
        if self.now() - ep.last_reply_done_at < protocol.SENSOR_MIN_DELAY_S:
            return
        async with self._turn_lock:
            ep = self.s.current_episode
            if (ep is not None and self._eff(ep) >= protocol.MIN_TURNS_BEFORE_TRIGGER and not ep.triggered
                    and self.now() - ep.last_reply_done_at >= protocol.SENSOR_MIN_DELAY_S):
                await self._signal(ep, "sensor", snapshot)

    async def force_trigger(self, snapshot=None, via: str = "dashboard") -> None:
        """Researcher's manual trigger (dashboard button, or Ctrl+Shift+Y on the participant page or dashboard).
        FIX2-E1: like the sensors, it only counts from the 2nd wrong reply of the current failure; earlier presses
        are logged and ignored, and the dashboard says so."""
        self.marker("force_trigger_pressed", via=via)
        async with self._turn_lock:
            ep = self.s.current_episode
            if ep is None:
                reason = "no_open_failure"
            elif ep.triggered:
                reason = "already_triggered"
            elif self._eff(ep) < protocol.MIN_TURNS_BEFORE_TRIGGER:
                reason = "before_2nd_wrong_reply"
            else:
                reason = None
            if reason:
                self.marker("force_trigger_ignored", via=via, reason=reason,
                            episode=ep.episode_id if ep else None, turn=ep.turn if ep else None)
                await self.dashboard({"type": "force_trigger_result", "ok": False, "reason": reason, "via": via})
                return
            await self._signal(ep, "manual", snapshot)
            await self.dashboard({"type": "force_trigger_result", "ok": True, "episode": ep.episode_id,
                                  "turn": ep.turn, "via": via})

    # ------------------------------------------------------------------ check-ins
    def _same_task(self, task_index: int) -> bool:
        s = self.s
        return (not s.ended) and s.phase in ("practice", "task") and s.task_index == task_index

    async def _open_probe(self, episode: str, kind: str, prompt: str) -> None:
        self.s.open_probe = episode
        if kind == "control":
            self.s.open_control_probe = episode
        self.marker("probe_open", episode=episode, kind=kind)
        await self.send({"type": "probe_open", "episode": episode, "prompt": prompt,
                         "phase_index": self.s.phase_index})

    async def _probe_later(self, ep: Episode) -> None:
        await asyncio.sleep(protocol.PROBE_AFTER_RESOLUTION_S)
        # SPEC-GAP: if another check-in is still open, wait for it to be answered instead of stacking two
        while self.s.open_probe is not None:
            if not self._same_task(ep.task_index):
                return
            await asyncio.sleep(0.5)
        if not self._same_task(ep.task_index):
            return
        ep.probe_sent = True
        await self._open_probe(ep.episode_id, "failure", FAILURE_PROBE_PROMPT)

    # SPEC-GAP: every answered failure check-in starts its own control timer; a control check-in is skipped when an
    # episode or another check-in is open at that moment (spec 6.3 conditions), so at most one is shown at a time.
    async def handle_probe_answer(self, answers: dict) -> None:
        answers = dict(answers or {})
        episode = answers.get("episode")
        self.marker("probe_answer", **answers)
        if self.s.open_probe == episode or episode is None:
            self.s.open_probe = None
        if self.s.open_control_probe == episode:
            self.s.open_control_probe = None
        self.s.last_probe_answered_at = self.now()
        if (protocol.CONTROL_PROBES and episode and not str(episode).startswith("control")
                and not self.s.control_timer_running):
            self.s.control_timer_running = True   # set here so two quick answers cannot start two timers
            self.spawn(self._control_probe_later(self.s.task_index))

    def _failure_probe_pending(self, task_index: int) -> bool:
        """An episode of this task closed (not aborted) whose own check-in has not been shown yet."""
        return any(e.closed and e.close_reason != "aborted" and not e.probe_sent and e.task_index == task_index
                   for e in self.s.all_episodes)

    async def _control_probe_later(self, task_index: int) -> None:
        """REVIEW A2: open a calm check-in once there has been a full calm CONTROL_PROBE_DELAY_S."""
        s = self.s
        s.control_timer_running = True
        try:
            step = min(1.0, max(0.01, protocol.CONTROL_PROBE_DELAY_S / 10))
            while True:
                await asyncio.sleep(step)
                if s.ended or s.phase != "task" or s.task_index != task_index:
                    return
                if s.current_episode is not None or s.open_probe is not None or s.open_control_probe is not None:
                    continue
                if self._failure_probe_pending(task_index):
                    continue
                if self.now() - max(s.last_episode_closed_at, s.last_probe_answered_at) < protocol.CONTROL_PROBE_DELAY_S:
                    continue
                s.control_probes += 1
                await self._open_probe(f"control_{s.control_probes}", "control", CONTROL_PROBE_PROMPT)
                return
        finally:
            s.control_timer_running = False
