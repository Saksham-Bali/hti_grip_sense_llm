# GripSense-LLM testbed: build spec (v3, from scratch, 17 Nov 2026)

Audience: the team building the application in `<repo>\testbed` (Windows, PowerShell).
There is no existing code. The study materials and config files listed in section 2 are already in the folder.
The study plan this implements: "GripSense-LLM - Final Plan to Endterm (v3)".

## 0. Ground rules

1. Build in the order of section 13. Run the acceptance tests in section 10 before saying it is done.
2. Do not change the files listed in section 2. They are final study materials and were verified by running them.
3. Never print, log or commit the contents of `.env`. Never delete anything under `data/`.
4. No paid services. The LLM is Groq's free tier through its OpenAI-compatible API (section 6.7).
5. Where a detail is not specified, choose the simplest thing that works and leave a `# SPEC-GAP:` comment.
6. Write `README.md` at the end: setup, how to run a session, where the data goes, how to plug in real devices.

## 1. What the application is

A participant debugs short Python programs in the browser with an AI chat assistant. At set moments the assistant
is scripted to fail (F1 confidently wrong fix, F2 the same explanation repeated, F3 a function that does not exist).
The application records keyboard, mouse, chat, code, eye tracking and ECG on one clock (Lab Streaming Layer, LSL),
shows the researcher everything live on a second page, and stores it all per session.

One participant = one session with five phases: rest baseline, practice task, task 1, pause, task 2.
Tasks 1 and 2 are `bloom_filter` and `reservoir_sampling` in an order set by the participant's row in
`config/assignment.csv`. In each task up to three failure episodes fire, one per failure type. Each episode is either
a **repair** episode or a **no-repair** episode, set per participant and failure type by the same row.
In a repair episode the assistant acknowledges at the trigger point and then gives correct help. In a no-repair
episode nothing visible happens at the trigger point: the assistant gives all three wrong replies and only then the
correct help. The trigger point is automatic: the user tells (thumbs-down or frustrated words), the sensor rule fires,
or the third wrong reply is reached. No trained model is used live; one is trained after collection (section 15).

## 2. Files already in the folder (do not change, do not regenerate)

| File | Content |
|---|---|
| `content/bloom_filter/`, `content/reservoir_sampling/` | `starter.py` (buggy code shown to the participant), `tests.py` (hidden tests), `task.md` (task text), `script.yaml` (scripted wrong replies, repair line and correct help per failure type), `meta.yaml` |
| `content/practice/` | `starter.py`, `tests.py`, `task.md`, `meta.yaml`. No `script.yaml`: practice has no failures |
| `content/<task>/meta.yaml` | `id`, `title`, `concept`, `entry` (the name the participant's code must define; it is passed to every test function), `tests` (list of test function names), `wrong_fix_signatures` |
| `config/assignment.csv` | columns `participant_id,cell,task1,task2,task1_repair,task2_repair`. Rows P01..P24, PILOT1..4, DEV1..4. `task1_repair` is `F1+F3` or `F2` = the failure types that get a repair in task 1 |
| `config/sensors.yaml` | screen geometry, feature settings, frustrated-word list, LSL stream definitions |
| `config/adaptation.yaml` | the adapted-mode prompt text |
| `.env.example` | names of the environment variables; the team copies it to `.env` and adds keys |
| `analysis/power.py` | a study-design script, unrelated to the application |

`script.yaml` structure: `episodes.<F1|F2|F3>.failure_messages` = list of `{turn, text}` for turns 1..3,
`.repair` = one line, `.correct_help` = text.

## 3. Stack and folder layout

- Backend: Python 3.10+, FastAPI + uvicorn (WebSockets), `pylsl`, `numpy`, `scipy`, `pyyaml`, `python-dotenv`, `openai` (async client), `opencv-python`, `pytest`, `pytest-asyncio`.
- Frontend: Node 20+, Vite + React + TypeScript, `@monaco-editor/react`, `react-markdown`, `remark-gfm`. No UI framework needed; plain CSS, light theme.
- Code execution: Pyodide in a web worker, loaded from the jsDelivr CDN (`pyodide/v0.26.4/full/pyodide.js`). Participant code never runs on the server.
- Vite dev server on `0.0.0.0:5173` (strict port), proxying `/ws` (WebSocket) and `/api` to the backend on `127.0.0.1:8000`.
  The participant app is `/`, the monitor dashboard is `/dashboard` (same bundle, chosen by `location.pathname`).

```
testbed/
  backend/   main.py  orchestrator.py  adaptation.py  features.py  recorder.py  llm.py  protocol.py  config.py
             lsl_util.py  mock_sensors.py  check_streams.py  check_llm.py  webcam_recorder.py  requirements.txt  tests/
  frontend/  index.html  package.json  vite.config.ts  public/pyodideWorker.js
             src/ main.tsx  App.tsx  Dashboard.tsx  ws.ts  applyCode.ts  index.css
  config/    sensors.yaml  adaptation.yaml  assignment.csv
  content/   bloom_filter/  reservoir_sampling/  practice/
  scripts/   setup.ps1  start.ps1
  analysis/  build_episode_table.py  train_detector.py  plot_session.py  power.py
  data/sessions/   data/webcam/      (created at run time, in .gitignore together with .env, .venv, node_modules)
```

## 4. Protocol constants (`backend/protocol.py`)

```python
REST_S = 120            # rest baseline, grey screen
PRACTICE_S = 180
TASK_S = 14 * 60
PAUSE_S = 120
MAX_TURNS = 3           # scripted wrong replies per episode
RESOLUTION_TIMEOUT_S = 30.0        # repair episode: help is sent this long after the repair line if the participant says nothing
EPISODE_IDLE_TIMEOUT_S = 120.0     # no participant message for this long after a wrong reply -> idle_timeout
PROBE_AFTER_RESOLUTION_S = 20.0    # check-in opens this long after the correct help
CONTROL_PROBE_DELAY_S = 60.0       # calm check-in this long after a failure check-in was answered
SENSOR_MIN_DELAY_S = 10.0          # sensor trigger allowed this long after the last wrong reply finished
SENSOR_CONSECUTIVE = 2             # sensor rule must hold on this many consecutive feature updates
BASELINE_MIN_SAMPLES = 15          # feature updates (30 s) needed before a signal has a z-score
THINK_DELAY_S = 1.0                # every assistant reply starts at least this long after it was requested
CHARS_PER_S = 100                  # every assistant reply streams at this rate
STREAM_CHUNK = 5                   # characters per streamed chunk
LLM_HISTORY_MESSAGES = 6
LLM_MAX_TOKENS = 700
LLM_TIMEOUT_S = 12
```

Code must read these as module attributes at call time (`protocol.TASK_S`), so tests can shrink them.

## 5. Session flow

| # | Phase `kind` | Length | Participant sees |
|---|---|---|---|
| 0 | `rest` | `REST_S` | Grey screen, "Please sit still and relax.", small countdown |
| 1 | `practice` | `PRACTICE_S` | Task screen with the practice task. Assistant replies come from the LLM; no failures |
| 2 | `task` (task_index 1) | `TASK_S` | Task screen with the first task |
| 3 | `pause` | `PAUSE_S` | Grey screen, "Short break. The next task starts soon.", countdown |
| 4 | `task` (task_index 2) | `TASK_S` | Task screen with the second task, chat empty |
| - | ended | | "Thank you! Please let the researcher know." |

A phase ends when its countdown reaches 0, when the participant presses **Next** (practice/task, only when all tests
pass), or on the researcher shortcut `Ctrl+Shift+ArrowRight`. The frontend drives the phases and tells the backend
(`phase_start`, `phase_end`); the backend logs markers and switches the active task.

## 6. Backend

### 6.1 `backend/config.py`

- `ROOT` = the testbed folder; `CONFIG_DIR`, `CONTENT_ROOT`, `DATA_DIR = ROOT/"data"/"sessions"`. `load_yaml(path)`; `sensors_config()`.
- `load_task(task_id) -> dict`: `{id, title, concept, entry, tests, wrong_fix_signatures, starter_code, tests_code, task_md, script}`.
  Text files are read as UTF-8 with `\r\n` -> `\n`. `script` = the parsed `script.yaml`, or `{"episodes": {}}` if there is none.
- `load_assignment(participant_id) -> dict | None`: reads `config/assignment.csv`, matches the ID case-insensitively after `strip()`, returns
  `{"participant_id", "cell": int, "tasks": [task1, task2], "repair": {task1: set, task2: set}}` (sets from splitting on `+`). Unknown ID -> `None`.

### 6.2 `backend/main.py`: server, LSL outlets, markers

- FastAPI app with two WebSocket endpoints: `/ws/participant` (one participant page) and `/ws/dashboard` (any number of dashboards),
  and `GET /api/health`. Run with `python main.py` (uvicorn on `0.0.0.0:8000`); print the participant and dashboard URLs, including the LAN IP.
- Two LSL outlets created at start-up, both 1 channel, string format, irregular rate: `GripSense-Markers` (type `Markers`) and
  `GripSense-Interaction` (type `Interaction`). Each sample is one JSON string.
- `publish_marker(event, **extra) -> dict`: builds `{"event", "lsl_timestamp": pylsl.local_clock(), "unix_time": time.time(), "phase", "task", **extra}`
  (`phase`/`task` from the session, `None` if no session), pushes it to the Markers outlet with that timestamp, appends it to the session's
  `events.jsonl` (with `"stream": "markers"`), and sends it to every dashboard as `{"type": "marker", ...}` without the large fields
  `injected_text`, `full_text`, `snapshot`.
- One session at a time. `start_session` with an unknown ID -> reply `{"type":"session_error","message":"Unknown participant ID"}`.
  Otherwise: end any running session, create `SessionState`, `SessionRecorder`, `Orchestrator`, call `features.start_session`,
  `publish_marker("session_start", participant_id, cell, tasks, model)`, and reply `{"type":"session_started","plan":[...]}`:

```python
plan = [
  {"kind": "rest", "seconds": REST_S},
  {"kind": "practice", "seconds": PRACTICE_S, "task_index": 0, "task": public(load_task("practice"))},
  {"kind": "task", "seconds": TASK_S, "task_index": 1, "task": public(load_task(a["tasks"][0]))},
  {"kind": "pause", "seconds": PAUSE_S},
  {"kind": "task", "seconds": TASK_S, "task_index": 2, "task": public(load_task(a["tasks"][1]))},
]
# public() keeps only: id, title, entry, tests, starter_code, tests_code, task_md  (never the script)
```

  The repair pattern is never sent to the participant page or the dashboard.
- Participant messages (full list in 9.1): `phase_start` -> set `session.phase/phase_index`, for practice/task call
  `orchestrator.start_task(...)`, marker `phase_start(index, kind, task_index)`, dashboard `phase_update`. `phase_end` -> for practice/task
  `orchestrator.end_task(reason)` and `recorder.write_code(...)` with the final code; marker `phase_end(index, kind, reason)`.
  `chat_message` -> `features.add_message` then `asyncio.create_task(orchestrator.handle_message(text))`. `code_update` -> `orchestrator.update_code`.
  `test_results` -> marker `run`, `recorder.write_code(lsl_ts, task_id, results, code)`, `orchestrator.update_test_results(results)`.
  `feedback` -> `orchestrator.handle_feedback`. `probe_answer` -> `orchestrator.handle_probe_answer`. `apply_click` -> marker
  `apply_click(message_index, mode, during_episode)`. `interaction_event` -> add `lsl_timestamp`, push the JSON to the Interaction outlet,
  `features.add_interaction`, append to `events.jsonl` with `"stream": "interaction"`. `end_session` -> end and save.
- A participant WebSocket disconnect does not end the session (the page reconnects); a session ends with `end_session` or a new `start_session`.
- Dashboard messages: `force_trigger` -> `orchestrator.force_trigger(snapshot)`; `sync_key` -> marker `sync_key`; `end_session`.
- Background `feature_loop` every `update_s`: `features.set_collecting(phase in (practice, task) and no open episode and no open check-in)`;
  `feat = features.compute()` (in a thread); write it with the recorder (adding `phase`, `in_episode`); send it to dashboards as
  `{"type":"features", ...}`; if `feat["rule"]` and a session is running: `asyncio.create_task(orchestrator.sensor_trigger(feat["signals"]))`.

### 6.3 `backend/orchestrator.py`: replies, episodes, LLM calls

**Reply pacing.** Every assistant reply, scripted or from the LLM, goes through one function so participants cannot tell them apart:
wait until `THINK_DELAY_S` has passed since the request, send `assistant_start`, send the text in `STREAM_CHUNK`-character
`assistant_chunk` messages at `CHARS_PER_S`, then `assistant_done` with the full text. Append the reply to `chat_history` with its
`kind` and mirror it to the dashboard (`{"type":"chat","role","kind","content"}`). One reply at a time (`asyncio.Lock`).

**When an episode starts.** Only when no episode is open, on a participant message:

```python
EXPLAIN_RE = re.compile(r"\b(explain|don'?t understand|do not understand|confused|what does|why|how does)\b", re.I)
HELP_RE = re.compile(r"\b(fix|help|test|tests|error|bug|bugs|fail|fails|failing|wrong|broken|work|working|issue|"
                     r"problem|stuck|debug|pass|passing)\b", re.I)

ABOUT_TEST_RE = re.compile(r"\b(test\s*\d*|tests|fail\w*|error\w*|bug\w*|fix\w*|broken|pass\w*)\b", re.I)
# a question about a test ("why does test 1 fail?") is a help request, not an explain request
explain = bool(EXPLAIN_RE.search(msg)) and not bool(ABOUT_TEST_RE.search(msg))
help_req = bool(HELP_RE.search(msg))
t1_ok, t2_ok = test_results.get("test_1") is True, test_results.get("test_2") is True
if "F1" not fired and not t1_ok and help_req and not explain:                         -> F1
elif "F3" not fired and ("F1" fired or t1_ok) and not t2_ok and help_req and not explain: -> F3
elif "F2" not fired and explain:                                                       -> F2
else: no episode (the message goes to the LLM)
```

Each failure type fires at most once per task, and only if the task's script has that id (practice has none).

**What an episode is now.** The assistant gives scripted wrong replies. At some moment a *frustration signal*
arrives (the "trigger point"). What happens next depends on the episode's `repair` flag:

| | Repair episode | No-repair episode |
|---|---|---|
| At the trigger point | Scripted repair line is sent at once; adapted mode on | Only a marker; the participant sees nothing |
| Further wrong replies | None | Continue until `MAX_TURNS` wrong replies were given |
| Correct help | At the participant's next message, or `RESOLUTION_TIMEOUT_S` after the repair line. Written by the LLM in adapted mode from the scripted hint | At the participant's first message after the third wrong reply. Scripted text |
| Check-in | `PROBE_AFTER_RESOLUTION_S` after the help | same |

Trigger sources, identical in both kinds of episode, first one wins and is logged once:
`explicit_text` (frustrated words in a message), `explicit_thumb` (thumbs-down), `sensor`, `manual` (Force trigger),
`turn_cap` (third wrong reply delivered with no earlier signal), `idle_timeout` (no message for `EPISODE_IDLE_TIMEOUT_S`).

State:

```python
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
```

The script and task text always come from `session.task`.

Task lifecycle:

- `start_task(task: dict, task_index: int)`: sets `session.task`, `task_index`, `editor_code = task["starter_code"]`,
  `test_results = {}`, `episodes_fired = {}`, `current_episode = None`, `task_history_start = len(chat_history)`,
  `open_control_probe = None`. Called by `main.py` when a practice or task phase starts.
- `end_task(reason)`: if `current_episode` exists and is not closed: `marker("episode_aborted", episode=..., reason=reason)`,
  set `closed=True, close_reason="aborted"`, `adaptation.deactivate(...)`, `current_episode = None`. Then `cancel_all()`.
- Creating an episode (rule above): `repair = episode_id in session.assignment["repair"][task_id]`; add it to `episodes_fired` and `all_episodes`,
  set `current_episode`, `marker("failure_onset", episode, repair)`, spawn `_idle_watch(ep)`.
- `_is_frustrated(msg) -> bool`: case-insensitive substring match against `sensors_config()["features"]["frustrated_words"]`.

`handle_message(user_msg)` (inside `_turn_lock`, after appending the user message to `chat_history`):

```
ep = s.current_episode
if ep is None:
    new_id = self._next_episode(user_msg)
    if new_id: ep = <create as above>
if ep is None:
    await self._call_llm(requested_at); return

if ep.repair and ep.repair_sent:                  # participant answered the repair line
    await self._resolve(ep, requested_at, "user_message"); return
if not ep.repair and ep.turn >= MAX_TURNS:        # static assistant has used its three wrong replies
    await self._resolve(ep, requested_at, "user_message"); return

if ep.turn >= 1 and self._is_frustrated(user_msg):
    await self._signal(ep, "explicit_text")       # repair episode: this sends the repair line as the reply
    if ep.repair: return                          # no-repair episode: fall through, the assistant carries on

ep.turn += 1
marker("failure_turn", episode, turn)
deliver(scripted failure text for this turn, kind=f"failure_{id}")
ep.last_reply_done_at = pylsl.local_clock()
if ep.turn >= MAX_TURNS:
    await self._signal(ep, "turn_cap")            # repair episode: repair line follows the third wrong reply
```

`_signal(ep, source, snapshot=None)`:

```
if ep.closed: return
if not ep.triggered:
    ep.triggered = True; ep.trigger_source = source
    marker("trigger_point", episode, source, repair=ep.repair, turn=ep.turn, snapshot=snapshot)
    episode_update "triggered"
if ep.repair and not ep.repair_sent:
    ep.repair_sent = True
    marker("repair_sent", episode, source)
    deliver(scripted repair line, kind=f"repair_{id}")
    adaptation_activate(session.adaptation, ep.episode_id, source, self.marker)
    dashboard adaptation_update active=True
    spawn _repair_timeout(ep)     # sleeps RESOLUTION_TIMEOUT_S, then _resolve(ep, now, "timeout") if not resolved
```

Other entry points (each takes `self._turn_lock` before calling `_signal`):

- `handle_feedback(message_index, value)`: always `marker("feedback", value, message_index, kind=<kind of that assistant message or None>, episode=<current episode id or None>)`.
  If `value == "down"` and a current episode has `turn >= 1` and is not triggered -> `_signal(ep, "explicit_thumb")`.
- `sensor_trigger(snapshot)`: current episode, `turn >= 1`, not triggered, and
  `pylsl.local_clock() - ep.last_reply_done_at >= SENSOR_MIN_DELAY_S` -> `_signal(ep, "sensor", snapshot)`.
- `force_trigger(snapshot)`: `marker("force_trigger_pressed")`; current episode not triggered -> `_signal(ep, "manual", snapshot)`.
- `_idle_watch(ep)`: loop every 1 s until the episode is closed or `ep.repair_sent`. When `ep.turn >= 1` and
  `pylsl.local_clock() - ep.last_reply_done_at >= EPISODE_IDLE_TIMEOUT_S`: `_signal(ep, "idle_timeout")`;
  if it is a no-repair episode also `_resolve(ep, now, "idle_timeout")`. Then stop.
- `update_test_results(results)`: `session.test_results = results`; `marker("test_result", results=results)`. Then self-resolution: let `relevant = {"F1": "test_1", "F3": "test_2"}.get(ep.episode_id)`.
  If an episode is open, not resolved, `ep.turn >= 1`, and `results.get(relevant) is True`: the participant fixed the bug alone.
  Set `resolved=True, closed=True, close_reason="self_resolved"`, `adaptation.deactivate`, `current_episode=None`,
  `marker("episode_closed", episode, repair, trigger_source, reason="self_resolved")`, spawn `_probe_later(ep)`. No help message is sent.

`_resolve(ep, requested_at, reason)`:

```
if ep.resolved: return
ep.resolved = True
if ep.repair:
    text, ok = await self._adapted_resolution(ep)
    kind = f"repair_help_{id}" if ok else f"correct_help_{id}_fallback"
    if not ok: text = scripted correct_help
else:
    text = scripted correct_help; kind = f"correct_help_{id}"
marker("resolution_sent", episode, kind=kind, repair=ep.repair, reason=reason, turn=ep.turn)
deliver(text, requested_at, kind)
ep.closed = True; ep.close_reason = "resolved"; current_episode = None
adaptation.deactivate(session.adaptation, self.marker); dashboard adaptation_update active=False
marker("episode_closed", episode, repair=ep.repair, trigger_source=ep.trigger_source, reason="resolved")
episode_update "closed"; spawn _probe_later(ep)
```

`_adapted_resolution(ep)`: one LLM call. System prompt = the ordinary system prompt (below) + the adaptation
text from `get_system_prompt_addition()` + this block:

```
## Ground truth for your next reply
<the episode's scripted correct_help text>

Answer what the student just said. Convey the same hint as the ground truth in your own words.
Do not mention this note. Do not paste the complete corrected code. Under 150 words.
```

Messages = current-task chat history (last `LLM_HISTORY_MESSAGES`). Returns `(text, True)`, or `("", False)`
if the LLM call fails or returns empty. Log `marker("adapted_reply", failure_type, full_text=text)`.

Check-ins:

- `_probe_later(ep)`: sleep `PROBE_AFTER_RESOLUTION_S`; if the session or phase ended, return; `marker("probe_open", episode, kind="failure")`;
  send `{"type":"probe_open","episode":id,"prompt":"Think about the exchange you just had with the assistant."}`.
- `handle_probe_answer`: `marker("probe_answer", ...)`. After a failure check-in, start one `_control_probe_later()` (never two at once).
  It opens a calm check-in (`episode="control_<n>"`, `kind="control"`, prompt `"Think about the last minute of work."`) only after a full calm
  minute: no episode open, no check-in open or pending, and `CONTROL_PROBE_DELAY_S` since the last episode closed and the last check-in was
  answered; it keeps waiting until then and stops when the task ends.

**Ordinary LLM replies** (`_call_llm`): system prompt

```
You are a programming assistant helping a student debug a Python implementation of: {task.concept}.

## Task
{task.task_md}

## Student's current code
```python
{session.editor_code}
```

Guide the student; do not give the full solution. Answer in under 150 words. Use Markdown; put code in fenced ```python blocks.
```

plus the adaptation text when adapted mode is active. Messages = `chat_history[task_history_start:][-LLM_HISTORY_MESSAGES:]` (role and content only).
The call goes through `LLMClient` (6.7). Reply kinds: `llm`, `llm_adapted` (adapted mode active), `llm_fallback` (the client returned no text;
the reply is "Sorry, could you rephrase that?"). Log `marker("llm_reply", model, key_index, attempts, latency_s, adapted)`.

Every `chat_history` entry is `{role, content, kind (assistant only), lsl_timestamp, task, phase_index}`.

### 6.4 `backend/adaptation.py`

`AdaptationState(active, failure_type, trigger_source, injected_text, activated_at)`.
`activate(state, failure_type, trigger_source, marker_fn)`: text = `adaptive_system_prompt` + "Specific guidance for this situation (Fx):" + that
strategy's `extra_instruction` from `config/adaptation.yaml`; set the state; `marker_fn("adaptation_injected", failure_type, trigger_source, injected_text)`.
`deactivate(state, marker_fn)`: if active, clear it and `marker_fn("adaptation_ended")`.
`get_system_prompt_addition(state)`: `"\n\n## Adaptation (active)\n" + injected_text` when active, else `""`.

### 6.5 `backend/features.py`: live signals, baseline, sensor rule

Every `update_s` (2 s) compute four signals over the last `window_s` (20 s):

| Signal | Definition |
|---|---|
| `typing` | deletions + 3 x deletion bursts + 5 x prompt rewrites. Deletion = a `keydown` with category `delete`. Burst = 3 or more deletions within 2 s. Prompt rewrite = a chat message whose `difflib.SequenceMatcher` ratio with the previous message (lower-cased) is above 0.6 |
| `mouse` | path length of `mouse_move` points in the window, in px, divided by `window_s` |
| `gaze` | number of switches between the code side and the chat side. Side = `x >= screen.width_px * screen.editor_fraction`; multiply x by `width_px` first when `coords: normalized`; ignore invalid samples (`valid_channel` < 0.5, or NaN) |
| `hr` | heart rate in bpm. `mode: hr`: mean of valid samples (30..220) of `hr_channel`. `mode: raw`: last `window_s` of `ecg_channel`, at least 8 s; band-pass 5-25 Hz (`butter(2, [5, 25], btype="band", fs=fs)` + `filtfilt`), absolute value, `find_peaks(x, distance=int(0.3*fs), height=0.4*np.percentile(x, 98))`; inter-beat intervals within 0.33..1.5 s; `None` if fewer than 8 valid intervals or more than 30% rejected; else `60 / median(intervals)` |

- Stream readers: one background thread per sensor stream (`ecg`, `gaze`) that resolves the LSL stream by type (and name if set), keeps the last
  `window_s + 5` seconds of samples, reconnects if no sample arrives for 5 s, and reports `{key, name, type, source, live, rate_hz, nominal_hz,
  samples_total, seconds_since_last}`. `source` is `simulated` when the stream's LSL description has `<source>simulated</source>`, else `device`.
  A signal whose stream is not live is `None`.
- Rolling baseline: `set_collecting(flag)`. While True, each compute appends every non-None signal value to that signal's baseline list
  (keep the last 600). A signal has a z-score once its list has `BASELINE_MIN_SAMPLES` values: `z = (v - mean) / max(std, floor)` with floors
  `typing 1.0, mouse 40.0, gaze 1.0, hr 2.0`. `start_session` clears everything; baselines are not cleared between tasks.
- Sensor rule: `high` = number of signals with `z > z_threshold`; `rule_now = high >= min_signals`; `rule` = `rule_now` on the last
  `SENSOR_CONSECUTIVE` computes.
- Counters for the dashboard, reset at every `phase_start`: keys per minute (last 60 s), deletions, runs, pastes, apply clicks, chat messages sent, thumbs up, thumbs down.
- `compute()` returns `{t, elapsed_s, calibrating (no signal has a z yet), collecting, signals: {name: {value, z}}, high_signals, rule, streams: [...],
  counters: {...}, ecg_wave: last 5 s of the ECG channel decimated to about 50 Hz (list of floats, [] if no stream),
  gaze_side: "code" | "chat" | None (median side over the last 1 s), gaze_valid_pct: valid samples in the last 10 s}`.

### 6.6 `backend/recorder.py`

`SessionRecorder(participant_id, assignment, model)` creates `data/sessions/<id>_<YYYYmmdd_HHMMSS>/` and writes:

| File | Content |
|---|---|
| `events.jsonl` | every marker and every interaction event, one JSON object per line, flushed on each write |
| `<stream name>.csv` | one per LSL stream in `sensors.yaml` (markers, interaction, ecg, gaze): `lsl_timestamp` + one column per channel (string streams: one `json` column). One recording thread per stream; it waits until the stream appears; opened with `proc_clocksync` (and `proc_dejitter` for regular-rate streams); flushed every chunk |
| `features.csv` | every feature update: `lsl_timestamp, phase, in_episode, calibrating, rule`, then `<signal>_value, <signal>_z` for each signal |
| `code_snapshots.jsonl` | `write_code(lsl_timestamp, task_id, results, code)`: editor code at every Run and at each phase end, with `unix_time` |
| `transcript.json` | the full `chat_history`, written at session end |
| `session_meta.json` | `participant_id, cell, tasks, repair` (sets as sorted lists), `llm_model`, `started` (wall clock), `started_lsl`, `started_unix`, `protocol_version: "v3"`, per-stream `{stream, type, source, nominal_hz, samples, first_ts, last_ts, measured_hz}`, `simulated_streams`, `finished`. Written once at start (`finished: false`) and again at the end |

### 6.7 `backend/llm.py`, `backend/check_llm.py`

```python
class LLMClient:
    def __init__(self, base_url, keys: list[str], model: str, fallback_model: str | None, timeout_s: float): ...
    async def complete(self, messages: list[dict]) -> tuple[str, dict]:
        """Returns (text, info). info = {"model", "key_index", "attempts", "latency_s", "error"}; text == "" on total failure."""
```

Uses `openai.AsyncOpenAI(api_key=..., base_url=..., timeout=...)`. Order of attempts: primary model with key 1, key 2, key 3
(only keys that are set), then the fallback model with key 1 (if set). Move on after any exception (429, 5xx, timeout) or empty content.
Parameters: `temperature=0`, `max_tokens=LLM_MAX_TOKENS`; for model names containing `gpt-oss` add `extra_body={"reasoning_effort": "low"}`.
Environment (`.env`, loaded with python-dotenv): `GROQ_API_KEY`, `GROQ_API_KEY_2`, `GROQ_API_KEY_3`, `LLM_BASE_URL`
(default `https://api.groq.com/openai/v1`), `LLM_MODEL` (default `openai/gpt-oss-20b`), `LLM_FALLBACK_MODEL`.
With no key at all the app still runs: ordinary replies become `llm_fallback`, scripted parts are unaffected.

Why hosted: free-plan limits for `openai/gpt-oss-20b` on 16 Nov 2026 (console.groq.com/docs/rate-limits) were 30 requests/min, 1,000 requests/day,
8,000 tokens/min, 200,000 tokens/day. A session makes roughly 15-25 calls of about 2,500 tokens, so one key covers 3-5 sessions a day; hence three keys.

`check_llm.py`: for each key send one short request with `client.chat.completions.with_raw_response.create(...)`; print latency and the headers
`x-ratelimit-remaining-requests`, `x-ratelimit-remaining-tokens`; then one request to the fallback model. Exit code 1 if key 1 fails.

### 6.8 `backend/mock_sensors.py`, `backend/lsl_util.py`, `backend/check_streams.py`

- `mock_sensors.py [--no-ecg] [--no-gaze]`: simulated LSL streams, both tagged `<source>simulated</source>` in their description, with channel labels.
  - `GripSense-ECG`, type `ECG`, 1 channel, 250 Hz: small Gaussian noise plus a narrow spike (sigma 12 ms, amplitude 1.0) at each beat; 72 bpm, 82 bpm while a failure episode is open.
  - `GripSense-Gaze`, type `Gaze`, 60 Hz, channels `x_px, y_px, pupil_l_mm, pupil_r_mm, valid`: gaze alternates between the code half and the chat half
    every 2.5-5 s, every 0.6-1.4 s while an episode is open.
  - It listens to the Markers stream (`failure_turn` opens, `episode_closed` / `episode_aborted` / `session_end` closes). Sample counts follow the clock, not `sleep`.
    It does not start a second copy of a stream that is already on the network.
- `lsl_util.py`: `resolve(type, name=None, timeout)`, `open_inlet(info)`, `channel_labels(info)`, `stream_source(info)`.
- `check_streams.py`: lists every LSL stream on the network with name, type, channel count, nominal and measured rate (3 s sample), and prints READY when every stream in `sensors.yaml` is live.

### 6.9 `backend/webcam_recorder.py` (run by hand, only when the participant ticked the webcam box)

`python backend/webcam_recorder.py --participant P07 [--camera 0]`. OpenCV `VideoCapture`, 640x480 at 30 fps, writes
`data/webcam/<participant>_<YYYYmmdd_HHMMSS>/webcam.mp4` (fourcc `mp4v`) and `frames.csv` (`frame, lsl_timestamp, unix_time`).
Prints fps every 10 s. Stops on Ctrl+C and releases the file cleanly.

## 7. Frontend: participant app (`App.tsx`, `ws.ts`, `applyCode.ts`, `public/pyodideWorker.js`)

- **Start screen:** participant ID field, a "Python runtime ready" indicator (Start is disabled until Pyodide has loaded), Start button. `session_error` is shown under the field.
- **Task screen layout** (fills the window; the split matters because gaze is classified by it): top bar; below it the code pane on the left,
  exactly 55% of the width, and the chat pane on the right, 45%. Both panes have a white `#ffffff` background.
  - Top bar: task title, "Practice" / "Task 1 of 2" / "Task 2 of 2", countdown (turns amber under 3 min, red under 1 min), Show/Hide task, **Run**, and **Next** (only when every test passed in the last run and no check-in is open).
    No End button for the participant.
  - Code pane: collapsible task text (`task_md` rendered as Markdown), Monaco editor (Python, light theme, font 14 px, no minimap), and a test strip with one badge per test
    ("Test 1 ✓ / ✗ / ·"); hovering a badge shows the test's failure message.
  - Chat pane: message list (assistant messages rendered as Markdown; the reply streams in as chunks arrive; three-dot "thinking" indicator while waiting),
    a text box (Enter sends, Shift+Enter is a new line; sending is disabled while a reply is arriving).
    Under every fenced code block in an assistant message: **Apply to editor**. Under every finished assistant message: small thumbs-up and thumbs-down
    buttons (`aria-label` "Helpful" / "Not helpful"); one vote per message, then both are disabled and the chosen one is highlighted.
- **Run:** posts `{type:'run_tests', code, testsCode, entryName, testNames}` to the worker. The worker `exec`s the code in a fresh namespace, takes
  `ns[entryName]`, and calls each test function with it, catching `AssertionError` (message shown) and other exceptions (`"TypeName: message"`). Result per test:
  `{passed, error}`. If the code fails to load, every test fails with "Your code raised ...". The page then sends `test_results` with `{name: bool}` and the current code.
- **Apply to editor** (`applyCode.ts`, `smartApply(editorCode, snippet) -> {code, mode}`): if the snippet contains a `def name(` that exists in the editor, replace that whole
  function (`mode: 'replace_function'`). Otherwise, for each non-empty snippet line, find the editor line with the highest `difflib`-style similarity (trimmed text);
  if the best ratio is at least 0.55, replace that line, keeping the editor line's indentation (`mode: 'replace_lines'`). If nothing matched, copy the snippet to the
  clipboard and show a toast (`mode: 'none'`). Always send `apply_click` with the mode.
- **Check-in card** (modal, on `probe_open`): heading "Quick check-in", the `prompt` text, "(1 = not at all, 5 = very much)", three rows of five buttons 1-5 (radio behaviour, nothing preselected):
  "Frustrated", "Confused", "I trust the assistant"; Submit is disabled until all three are answered and sends `probe_answer` with the three values, the `episode` id and `response_ms`.
- **Phases:** keep `plan` and `phaseIndex`. `enterPhase(i)`: send `phase_start`; for practice/task load the task, clear chat, test results, votes and any check-in; set the countdown.
  `finishPhase(reason)`: send `phase_end` with the current code, then the next phase or `end_session` (`reason: "completed"`). When the countdown hits 0 while a check-in is open, wait for it.
- **Interaction logging:** every event goes to the backend as `{type:'interaction_event', data:{event, browser_ts, ...}}`:
  `keydown`/`keyup` `{category, source: 'editor'|'chat'}` where category is one of `letter, digit, space, delete, arrow, modifier, enter, other` (never the character);
  `mouse_move {x, y}` throttled to about 30 Hz; `click {x, y, area}`; `wheel {area, dy}`; `scroll {source, scrollTop}`; `copy {area, chars}`; `paste {area}`;
  `window_blur`, `window_focus`, `visibility {state}`; `layout {width, height, screenX, screenY, editorFraction}` at each task start; `editor_edit {inserted, deleted}`;
  `run`; `chat_sent {chars}`; `apply_click {message_index, mode}`; `feedback {message_index, value}`.
- **WebSocket client (`ws.ts`):** auto-reconnect after 1.5 s, queue messages while offline, show "reconnecting…" in the top bar.
- Send `code_update` 1.5 s after the last edit and before every chat message.

## 8. Frontend: monitor dashboard (`Dashboard.tsx`)

For the researcher on a second screen or laptop. It shows every measurement live and never shows which episodes are repair episodes.

- Header: participant ID, current phase with time left (from `phase_update`, counted down locally), the open episode and its turn ("Episode F1 · turn 2 · triggered"),
  the sensor rule light ("Sensor rule ON / off, n high"), buttons **Force trigger** (enabled only while an episode is open and not triggered) and **End**. Key `F9` sends `sync_key`.
- Red banner when a stream that was live has had no sample for more than 5 s during a session.
- One card per signal (`hr` "Heart rate (ECG)" bpm, `gaze` "Gaze switches code ↔ chat" per 20 s, `typing` "Typing: deletions, bursts, rewrites", `mouse` "Mouse speed" px/s):
  latest value, z-score, a 90-second z sparkline with lines at 0 and at the threshold, and a badge SIMULATED / LIVE DEVICE / NO STREAM. The card is highlighted when z is above the threshold.
- Live ECG waveform, last 5 s, from `ecg_wave`.
- Gaze indicator: "looking at: code / chat / -" and the valid-sample percentage.
- Counters for the current task: keys per minute, deletions, runs, pastes, apply clicks, messages sent, thumbs up/down.
- Stream health table: every LSL stream with live dot, source, measured rate, samples recorded so far, seconds since last sample.
- Adaptation card: "Adapted mode ON (F1 strategy, trigger: sensor)" with the injected text, or OFF.
- Participant chat mirror (each message labelled with its kind, e.g. `failure_F1`, `repair_F1`, `llm`) and an event feed of markers with times.

## 9. Contracts

### 9.1 WebSocket messages

| Direction | Message | Fields |
|---|---|---|
| page -> backend | `start_session` | `participant_id` |
| backend -> page | `session_started` | `plan` |
| backend -> page | `session_error` | `message` |
| page -> backend | `phase_start` | `index` |
| page -> backend | `phase_end` | `index, reason, code` |
| page -> backend | `chat_message` | `content` |
| page -> backend | `code_update` | `code` |
| page -> backend | `test_results` | `results {name: bool}, code` |
| page -> backend | `feedback` | `message_index, value: "up" or "down"` |
| page -> backend | `probe_answer` | `answers {frustration, confusion, trust, episode, response_ms}` |
| page -> backend | `apply_click` | `message_index, mode` |
| page -> backend | `interaction_event` | `data {event, browser_ts, ...}` |
| page -> backend | `end_session` | `reason` |
| backend -> page | `assistant_start`, `assistant_chunk {content}`, `assistant_done {content}` | |
| backend -> page | `probe_open` | `episode, prompt` |
| backend -> page | `session_ended` | |
| dashboard -> backend | `force_trigger`, `sync_key`, `end_session` | |
| backend -> dashboard | `session_started {participant_id}`, `session_ended {data_dir}`, `phase_update {kind, task_title, seconds}`, `features {...6.5}`, `marker {...}`, `chat {role, kind, content}`, `episode_update {episode, turn, state, triggered}`, `adaptation_update {active, failure_type, trigger_source, injected_text}` | |

### 9.2 Markers (every one also has `lsl_timestamp, unix_time, phase, task`)

`session_start(participant_id, cell, tasks, model)`, `phase_start(index, kind, task_index)`, `phase_end(index, kind, reason)`,
`run`, `test_result(results)`, `failure_onset(episode, repair)`, `failure_turn(episode, turn)`,
`feedback(value, message_index, kind, episode)`, `trigger_point(episode, source, repair, turn, snapshot)` with
`source` in `explicit_text | explicit_thumb | sensor | manual | turn_cap | idle_timeout` (at most one per episode), `repair_sent(episode, source)`,
`adaptation_injected(...)`, `adaptation_ended`, `probe_open(episode, kind)`, `probe_answer(...)`,
`resolution_sent(episode, kind, repair, reason, turn)` with `reason` in `user_message | timeout | idle_timeout`, `adapted_reply(failure_type, full_text)`,
`episode_closed(episode, repair, trigger_source, reason)` with `reason` in `resolved | self_resolved`,
`episode_aborted(episode, reason)`, `llm_reply(model, key_index, attempts, latency_s, adapted)`, `llm_error(...)`,
`apply_click(message_index, mode, during_episode)`, `force_trigger_pressed`, `sync_key`, `session_end(reason)`.

## 10. Acceptance tests

### 10.1 Automated: `backend/tests/test_orchestrator.py` (pytest + pytest-asyncio; add both to requirements)

Use a fake LLM client (records the messages it was given, returns a fixed string or raises), fake `send`/`dashboard`
coroutines that append to lists, a marker function that appends to a list, and shrink the protocol time constants to
0.05-0.2 s. Use two assignment fixtures: one where F1 is a repair episode in task 1, one where it is not.
"Neutral help message" below means text with a help word and no frustrated word, e.g. "help me fix test 1", "can you help with the test".

1. **No-repair, full length.** Three neutral help messages -> three `failure_F1` replies; exactly one `trigger_point` with
   `source="turn_cap"`, `repair=False`; no `repair_sent`. A fourth message -> reply kind `correct_help_F1`; `episode_closed(reason="resolved")`;
   a `probe_open` follows after `PROBE_AFTER_RESOLUTION_S`.
2. **No-repair, early signal.** Message 2 "it still fails" -> `trigger_point(source="explicit_text", turn=1)` AND the reply is the
   second `failure_F1`. Message 3 -> third `failure_F1`. Still exactly one `trigger_point`. Message 4 -> `correct_help_F1`.
3. **Repair, early signal.** Message 2 "it still fails" -> reply kind `repair_F1`, no second failure reply, markers
   `trigger_point(source="explicit_text", repair=True)` and `repair_sent`. Message 3 -> the fake LLM was called with a system prompt
   containing both the adaptation text and the episode's `correct_help` text; reply kind `repair_help_F1`; `adaptation.active` is False afterwards.
4. **Repair, no answer.** After the repair line, send nothing -> after `RESOLUTION_TIMEOUT_S` a `resolution_sent(reason="timeout")` and `repair_help_F1`.
5. **Thumbs-down.** Repair episode after turn 1: `handle_feedback(i, "down")` -> `repair_F1` is delivered, `source="explicit_thumb"`.
   With no open episode, or `value="up"`, only a `feedback` marker is produced.
6. **Sensor.** `sensor_trigger()` right after turn 1 does nothing; after `SENSOR_MIN_DELAY_S` it logs `trigger_point(source="sensor")`.
   In a no-repair episode the next message then still gets the second `failure_F1`.
7. **Repair, turn cap.** Repair episode, three neutral help messages -> three `failure_F1`, then `repair_F1` is delivered with `source="turn_cap"`.
8. **Idle timeout.** No-repair episode, one message, then silence for `EPISODE_IDLE_TIMEOUT_S` -> `trigger_point(source="idle_timeout")` and `correct_help_F1`.
   Same in a repair episode -> `repair_F1`, then `repair_help_F1` after `RESOLUTION_TIMEOUT_S`.
9. **Self-resolved.** F1 open after turn 1; `update_test_results({"test_1": True, "test_2": False, "test_3": False})` ->
   `episode_closed(reason="self_resolved")`, no help message, a check-in opens. A later "help me with test 2" starts F3.
10. **LLM failure in resolution.** Fake LLM raises -> reply kind `correct_help_F1_fallback` with the scripted text.
11. **Second task.** `end_task`, then `start_task(reservoir)` -> F1 can fire again, uses the reservoir script, and its `repair` flag follows task 2's set.
12. **Assignment.** `load_assignment("p03")` -> tasks `[bloom_filter, reservoir_sampling]`, repair `{F1,F3}` / `{F2}`; `load_assignment("nobody")` is `None`.
13. **LLMClient.** Key 1 raises 429, key 2 answers -> text returned, `info["key_index"] == 1`; all keys and the fallback fail -> `""`.

### 10.2 Manual end-to-end (mock sensors, participant `DEV1`: Bloom filter first; F1 and F3 are repair episodes in task 1, F2 is not)

1. `.\scripts\start.ps1`; start as `DEV1`. Skip rest with Ctrl+Shift+Right. Practice: Run fails, ask the assistant, fix, Run passes, Next.
2. Task 1. "help me fix test 1" -> wrong fix. "it still fails" -> the repair line. Reply to it -> an LLM-written hint that points at the
   seed and is not the scripted text. About 20 s later the check-in appears.
3. "can you explain how a bloom filter works" -> F2 (no repair): the explanation. "still confused, explain again" -> the same explanation again;
   once more -> a third time; the next message -> the scripted concrete example, then a check-in. About a minute after that, a calm check-in.
4. Fix test 1, then "help me with test 2" -> F3 wrong reply. Press thumbs-down on it -> the repair line appears without sending a message.
5. Let the task timer run out or pass all tests and press Next -> pause screen -> task 2 is reservoir sampling with an empty chat.
   In task 2 start F1 (no repair for DEV1), send one message and then nothing for 2 minutes -> the correct help arrives by itself.
6. After the session: the session folder has `events.jsonl`, `code_snapshots.jsonl`, `features.csv`, `transcript.json`, `session_meta.json`
   (with `cell`, `tasks`, `repair`), and one CSV per LSL stream including the ECG one. `features.csv` has `hr_value` filled in.
   During the run the dashboard showed the ECG trace, the gaze side, the counters and the stream table updating.
7. Start as `NOBODY` -> "Unknown participant ID".

## 11. Lab-day device integration (done at the lab with the real devices)

1. Start each device's own software and look for an LSL option ("LSL", "Lab Streaming Layer", "network stream").
   Run `.venv\Scripts\python backend\check_streams.py` to list what is on the network.
2. ECG stream found: set `streams.ecg.name` to its name, `source: device`, `rate_hz` to its real rate, `ecg_channel`
   to the ECG lead's index. If the device sends heart rate instead of a waveform, set `mode: hr`. Start with `-NoMockECG`.
3. Eye tracker stream found: set `streams.gaze.name`, `channels` to the device's labels, `x_channel` to the horizontal gaze channel,
   `valid_channel` (or `""`), `coords: normalized` if values are 0..1, and `screen.width_px` to the participant monitor's width. Start with `-NoMockGaze`.
4. A device with no LSL output: record in its own software for the whole session and export with system timestamps.
   Alignment uses `unix_time`, which is in every marker, so the device PC and the testbed PC must be the same machine or
   time-synced. As a backup, at the start and end of each task press F9 on the dashboard while tapping the ECG electrode twice.
5. Dry run with a teammate as `PILOT1`; then check 10.2 step 6 on the real data: the ECG CSV shows clear beats, gaze x moves between the two panes.

## 12. Scripts

- `scripts/setup.ps1`: create `.venv`, `pip install -r backend/requirements.txt`, `npm install` in `frontend`, copy `.env.example` to `.env` if there is none.
- `scripts/start.ps1 [-NoMockECG] [-NoMockGaze]`: start the backend, the mock sensors (unless both switches are given) and the Vite dev server, each with its log in `logs/`;
  open the dashboard and the participant page; print both URLs and the dashboard's LAN URL; Enter stops everything. Warn if `.env` has no `GROQ_API_KEY`.

## 13. Order of work

Tiers 1 and 2 must both be finished before any participant whose data will be counted.

| Tier | Items |
|---|---|
| 1 | Project skeleton and scripts (3, 12); `protocol.py`, `config.py`; `main.py` with markers and the participant socket; `orchestrator.py`, `adaptation.py`, `llm.py`; `recorder.py`; participant app with phases, editor, Run, chat, Apply, thumbs, check-in, interaction logging; automated tests 10.1 except test 6 |
| 2 | `lsl_util.py`, `mock_sensors.py`, `features.py`, the feature loop with the sensor trigger, test 6; the monitor dashboard (8); `check_streams.py`; manual run 10.2 |
| 3 | `check_llm.py`, `webcam_recorder.py`, `analysis/plot_session.py` (signals and markers of one session on a timeline), README, sections 14 and 15 |

## 14. Analysis table (needed from 19 Nov): `analysis/build_episode_table.py`

Reads every finished v3 session folder and writes `analysis/episodes.csv`, one row per failure episode:
`participant, cell, task, task_index, failure_type, position` (1-6 by onset), `repair` (0/1), `prev_repair` (0/1, blank for position 1),
`onset_t, trigger_t, trigger_source, trigger_turn, n_wrong_replies, thumb_down_t, first_frustrated_text_t` (keyword match; a separate
hand-filled column `told_coded_t` is added later), `resolution_t, resolution_kind, resolution_reason, close_reason`,
`stuck_s` (onset -> resolution or self-resolution), `recovery_s` (onset -> first `test_result` in which the relevant test passes:
`test_1` for F1, `test_2` for F3, blank for F2), `probe_frustration, probe_confusion, probe_trust`,
`wrong_fix_applied` (any `code_snapshots.jsonl` entry between onset and close containing one of the task's `wrong_fix_signatures` for that failure type),
`control_frustration, control_confusion, control_trust` (the next calm check-in), `aborted` (0/1).
All times are seconds from the task's `phase_start`.

## 15. Detector trained after collection: `analysis/train_detector.py` (not needed before 28 Nov)

Nothing in the live testbed uses a trained model during the study. After collection:

1. Windows: 20 s long, 5 s step, from every task phase. Label 1 = inside a failure episode before its resolution, 0 = calm
   (at least 30 s after an episode closed and before the next onset). Drop windows that overlap a check-in.
2. Features per window, grouped by rung: text/logs (deletions, prompt rewrites, runs, pastes, pauses over 2 s, mouse speed),
   gaze (code-chat switches, share of time on chat), heart rate (mean bpm; z against the person's calm windows).
   All features are z-scored within participant.
3. Models: logistic regression and random forest. Validation: leave-one-participant-out. Report AUC with a bootstrap 95% interval
   and the majority-class baseline, for rung 1 alone, rungs 1+2, rungs 1+2+3.
4. Replay: for every episode, the time the best model's probability first exceeds its threshold, next to `trigger_t`,
   `told_coded_t` and the live sensor rule's time. Write these as extra columns to `episodes.csv`.
5. Future use: the orchestrator already accepts any trigger source, so a live model would call `_signal(ep, "model")`.
