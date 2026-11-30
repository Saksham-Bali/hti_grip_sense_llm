# GripSense-LLM testbed — protocol v4 (this folder: `testbed_v4`)

This is the redesigned study (6 short exercises, one baseline, counterbalanced control / repair / no-repair). It is
a full copy of the testbed; the original `testbed` folder is unchanged. What changed and why: `CHANGES_V4.md`.
The v3 instructions further down still apply to v3 (`scripts\start.ps1 -Protocol v3`).

## v4 run sheet

**1. Setup (once).** Nothing new to install: the same conda env `gripsense` and the copied `frontend\node_modules`
and `tools\node` are used. If `start.ps1` says something is missing, run `powershell -ExecutionPolicy Bypass -File scripts\setup.ps1 -Conda`.

**2. API keys (once, then before each collection day).**
- In the Groq console, check which organization each of the three keys belongs to. Keys in the same organization
  share ONE set of limits (30 requests/min, 1,000 requests/day, 8,000 tokens/min, 200,000 tokens/day on the free plan).
  Edit `config\llm_limits.yaml` -> `key_scopes` (e.g. `[org_a, org_a, org_b]`). Until you do, all keys count as one.
- `python backend\check_v4_llm.py --quota` (cheap): which keys work, requests left today, sessions that fit.
- Once (not right before a participant): `python backend\check_v4_llm.py --render` renders every reply of every
  exercise with the real model (about 40 requests) and writes `check_v4_llm_report.md`. Read it: replies should sound
  natural and confident, and give nothing away. Use `--items c_first_index,m_closure` to check a few only.

**3. Before each participant**
- Calibrate in Gazepoint Control; start the PPG app recording (wrist band on).
- `powershell -ExecutionPolicy Bypass -File scripts\start.ps1 -Gazepoint -NoMockECG`
- Open the dashboard on your phone at the LAN address the script prints (`http://<laptop-ip>:5173/dashboard`).
  Check: eye tracker line green (>= 55 Hz, valid >= 50 %), tick "PPG app is recording", API line green.
- Consent form signed. Participant page: `http://localhost:5173/`, full screen (F11). Enter `P05`, `P06`, ...
  (the number picks the counterbalancing row: P05-P10 complete one balanced block of six).

**4. During the session (about 30-35 min)**
- The participant reads the instructions and clicks "I'm ready"; the one 60-s baseline starts and is never repeated
  (a reload or reconnect continues it). Six exercises follow, each with a 3-question check-in; a 30-s break after
  exercise 3; then a short questionnaire and the debrief (the correct answers, and that some replies were deliberately
  wrong).
- **Flag** on the phone when you see clear frustration with the assistant: an explicit complaint, or repeated
  dissatisfaction after a wrong reply. Not for sighs, leaning back, looking away, fast typing or repeated Run clicks on
  their own. Choose a reason first if you can. A flag counts only when the phone shows "✓ Flag recorded"; otherwise
  press again or use Ctrl+Shift+Y on the laptop (nothing appears on the participant's screen).
- Skip exercise / End session are on the dashboard (End also for withdrawal).
- The participant page may be reloaded at any time; everything (code, chat, timer) is restored.

**5. After the session**
- Stop the PPG recording, press Enter in the start window.
- `python analysis\merge_session.py --session data\sessions\<P0x_...> --ppg <ppg_folder>`
  -> `merged_windows.csv` (all v3 columns, plus `protocol, pos, item, task_type, condition, state, since_help_s,
  in_baseline, hr_bz, pupil_bz`) and `sync_report.json` with `baseline` (single-baseline statistics per modality,
  or "insufficient") and `coverage` (which modalities meet the inclusion rule for this participant).
- Report v4 participants separately from P01-P04; never pool rows without filtering on `protocol`.

**Pilot checklist (one full session on the real setup before collecting)**
- [ ] Baseline ends by itself; timers match; the session takes about 30-35 min.
- [ ] The pilot person used the assistant in most exercises; replies felt natural, not scripted.
- [ ] Apply / Undo / Run feedback worked; a repair actually appeared after a phone flag (repair exercises).
- [ ] Every phone flag showed "✓ Flag recorded".
- [ ] `merge_session.py` runs; `sync_report.json` coverage is acceptable for gaze and PPG.
- [ ] Afterwards: freeze `content_v4/`, `config/v4_schedule.yaml` and `backend/protocol_v4.py`; log any later change
      in `CHANGES_V4.md` and bump `CONTENT_VERSION` in `protocol_v4.py`.

**Testing without devices or quota**
- `scripts\start.ps1 -Fast` (short timers, mock sensors; recorded as fast mode). Use IDs like `DEV1`; add `?row=3` to
  the page URL to pick a schedule row; the dashboard can reveal conditions for DEV IDs only.
- `python tools\llm_stub.py` + `$env:LLM_BASE_URL='http://127.0.0.1:8099/v1'` before `start.ps1` = no Groq quota used.
- `python tools\verify_v4_content.py` (content), `python -m pytest backend` (all tests),
  `node tools\test_apply_parity.mjs` (Apply), `python tools\e2e_v4.py` (browser test; needs Playwright).

**Changing content:** edit `content_v4\code\*.yaml` or `content_v4\mcq\*.yaml`, then `python tools\verify_v4_content.py`
must print ALL GOOD. Spare items (`spare: true`) can replace a scheduled item in `config\v4_schedule.yaml`
(replace the id in every row so the balance stays intact).

---

# GripSense-LLM testbed

Data-collection application for the GripSense-LLM study. A participant debugs short Python programs in the
browser with an AI chat assistant that is scripted to fail at set moments. Keyboard, mouse, chat, code, eye
tracking and ECG are recorded on one clock (Lab Streaming Layer) and shown live to the researcher.

The build spec is `IMPLEMENTATION_SPEC_v3.md`. Study materials in `content/` and `config/` are final: do not edit
them, except `config/sensors.yaml` on the lab day (section "Connecting the real devices").

## 1. One-time setup (Windows, PowerShell)

Needs **conda** (Anaconda or Miniconda; the env is created for you) or Python 3.10+. Node.js is included in
`tools\node` and used automatically when Node is not installed.
The lab PC needs internet: the Python runtime (Pyodide), the code editor (Monaco) and the LLM (Groq) come from the web.

```powershell
cd <repo>\future_platform_v4
powershell -ExecutionPolicy Bypass -File scripts\setup.ps1 -Conda
conda activate gripsense
```

`-Conda` creates the conda env `gripsense` (Python 3.12, conda-forge) if it does not exist and installs into it
(without `-Conda` a `.venv` is used instead; `start.ps1` finds the `gripsense` env on its own, activated or not,
and prefers it over `.venv`). It also installs the Python and frontend packages, and creates `.env` from `.env.example` if it is
missing. Put the Groq keys in `.env` (`GROQ_API_KEY`, `GROQ_API_KEY_2`, `GROQ_API_KEY_3`; never commit or share
this file). Then check:

```powershell
python -m pytest backend          # 20 automated tests (spec 10.1 + review fixes)
python backend\check_llm.py       # every key answers; prints remaining rate limit
```

The first time Python starts, Windows Firewall may ask about network access: allow it on private networks
(LSL and the dashboard over the LAN need it).

All `python ...` commands below assume `conda activate gripsense` in that terminal.

## 2. Running a session

```powershell
powershell -ExecutionPolicy Bypass -File scripts\start.ps1                 # simulated ECG + gaze
powershell -ExecutionPolicy Bypass -File scripts\start.ps1 -NoMockECG -NoMockGaze   # both real devices
powershell -ExecutionPolicy Bypass -File scripts\start.ps1 -Gazepoint -NoMockECG    # lab setup: Gazepoint eye tracker, no ECG
powershell -ExecutionPolicy Bypass -File scripts\start.ps1 -Gazepoint -Movesense   # lab setup: Gazepoint + Movesense ECG
```

`-Movesense` also starts `backend\movesense_lsl.py`, which connects to the Movesense ECG chest strap over Bluetooth
(GATT SensorData Protocol, firmware 2.3+) and publishes the LSL stream `Movesense-ECG` (`ECG` in raw counts,
`sensor_ts_ms`) at 250 Hz; it keeps scanning until the strap is worn and reconnects if the link drops. Its log is
`logs\movesense_*.log` (it reports the received rate every 10 s). The strap must not be paired in Windows Bluetooth
settings or connected to a phone app. Check it alone first: `python backend\movesense_lsl.py --scan`.

`-Gazepoint` also starts `backend\gazepoint_lsl.py`, which reads Gazepoint Control (Open Gaze API, 127.0.0.1:4242)
and publishes it as the LSL stream `Gazepoint-Gaze` (`x_px, y_px, pupil_l_mm, pupil_r_mm, valid, pupil_l_px,
pupil_r_px, gp_time`). Gazepoint Control must be open and calibrated first; its log is `logs\gazepoint_*.log`.
Do not run mock ECG in real sessions: simulated heartbeats would feed the sensor trigger.

The script starts the backend, the mock sensors (unless both switches are given) and the web server, writes their
logs to `logs\`, and opens two browser tabs:

| Page | URL | Who |
|---|---|---|
| Participant | http://localhost:5173/ | participant screen; press **F11** for full screen (gaze is classified by the 55/45 split of the *screen*) |
| Dashboard | http://localhost:5173/dashboard | researcher; from another laptop use the LAN URL the script prints |

Press **Enter** in the PowerShell window to stop: the running session is closed and saved first.

Flow: participant types their ID (e.g. `P07`) and presses Start once "Python runtime ready" is green →
rest 1 min → task 1 (10 min) → pause 1 min → task 2 (10 min) → "Thank you" (about 22 min; FIX4, 26 Nov: tasks 10 min
for time pressure, 3 bugs stay and nobody has to finish; FIX3: no practice task, shorter rest/pause; set back with
`INCLUDE_PRACTICE` and the times in `backend/protocol.py`).
A practice/task phase ends when the timer runs out or when the participant presses **Next** (only after all tests
pass). Researcher keys: **Ctrl+Shift+→** on the participant page skips to the next phase; **F9** on the dashboard
logs an optional `sync_key` marker (not needed since FIX2). The dashboard **End** button ends the session; **Force trigger** fires the trigger point of
the open episode by hand.

Notes:
- If the participant page is reloaded, the session keeps running in the backend, but the page returns to the start
  screen; entering the ID again starts a **new** session folder. Avoid reloading.
- The dashboard never shows which episodes are repair episodes (the `repair` flag is not sent to it). It does show the
  repair line and the adaptation card once a repair has actually happened.
- Without a Groq key, ordinary replies are "Sorry, could you rephrase that?" (kind `llm_fallback`) and repair-episode
  help falls back to the scripted text (kind `correct_help_Fx_fallback`); all scripted parts still work.
- Episode rules after the 18 Nov pilot (constants in `backend/protocol.py`):
  - Every failure gives at least **2 wrong replies** before any trigger (sensor, thumbs-down, frustrated words, idle)
    can fire (`MIN_TURNS_BEFORE_TRIGGER`); **Force trigger** is not limited.
  - The assistant **never posts on its own**: a trigger only arms the repair. The repair line answers the
    participant's next message and the help answers the message after that (no more 30 s auto-help).
  - F2 (explanation loop) also starts without "explain/why" words: on the next message once F3 has happened or
    test 2 already passes. A new failure starts at least `MIN_EPISODE_GAP_S` (30 s) after the previous one closed.
  - One check-in per failure, two questions (Frustrated, trust; "Confused" dropped); calm (control) check-ins are
    off (`CONTROL_PROBES = False`).
  - **F4** (second confidently wrong fix, for test 3) in both tasks: starts on a help message while test 3 fails, once
    F3 has happened or test 2 passes. Order is F1 -> F3 -> F4 -> F2 (F2 also any time on "explain/why").
    `assignment.csv`: F4 is repaired together with F2, so every task has 2 repair and 2 no-repair failures.
  - Scripted wrong replies "think" 3-5 s before they start (`FAILURE_THINK_DELAY_S`); other replies 1 s.
  - The chat is saved line by line in `chat.jsonl` in the session folder (plus `transcript.json` at the end).
  - Simulated sensors react only from the 2nd wrong reply and in about 60% of failures (`mock_sensors.py`), so a
    demo shows a mix of trigger sources.
  - Ordinary assistant replies may not give whole functions: code blocks over `LLM_MAX_CODE_LINES` (3) are rewritten
    once as a hint (marker `llm_reply_too_much_code`).
  - **Apply to editor** replaces every function in the snippet and adds missing imports; a click that changes nothing
    shows "Your code already contains this change." (`apply_click` marker has `changed`).

## 3. Where the data goes

One folder per session: `data\sessions\<ID>_<YYYYmmdd_HHMMSS>\`. Every file is flushed as it is written, so a
crash loses at most the last line.

| File | Content |
|---|---|
| `events.jsonl` | every marker (`"stream": "markers"`) and every interaction event (`"stream": "interaction"`) |
| `GripSense-Markers.csv`, `GripSense-Interaction.csv` | the two backend LSL streams as recorded back from LSL (`lsl_timestamp, json`) |
| `GripSense-ECG.csv`, `GripSense-Gaze.csv` (or the device stream names) | one CSV per sensor stream: `lsl_timestamp` + one column per channel |
| `features.csv` | every 2 s: phase, in_episode, calibrating, sensor rule, value and z of `typing, mouse, gaze, hr` |
| `code_snapshots.jsonl` | editor code at every Run and at each phase end, with test results |
| `transcript.json` | the whole chat (written at session end) |
| `session_meta.json` | participant, cell, tasks, repair pattern, model, start times, per-stream sample counts and rates, `finished` |

Webcam recordings (optional, `backend\webcam_recorder.py --participant P07`) go to `data\webcam\`.

Analysis:

```powershell
python analysis\build_episode_table.py        # -> analysis\episodes.csv (one row per episode)
python analysis\plot_session.py data\sessions\P07_20261117_101500   # -> timeline.png in that folder
python analysis\train_detector.py              # after collection (spec 15)
```

## 4. Connecting the real devices (lab day, spec 11)

1. Start each device's own software and turn on its LSL output ("LSL", "Lab Streaming Layer", "network stream").
   Then list what is on the network:
   ```powershell
   python backend\check_streams.py
   ```
2. **ECG** found: in `config\sensors.yaml` set `streams.ecg.name` to its name, `source: device`, `rate_hz` to its
   real rate, `ecg_channel` to the ECG lead's index (0-based). If the device sends heart rate instead of a waveform,
   set `mode: hr` and `hr_channel`. Start with `-NoMockECG`.
   **Movesense chest strap**: nothing to edit (optionally set `streams.ecg.movesense_serial`); start with
   `-Movesense` (see section 2). If its log says the firmware is too old, update it once with the Movesense
   Showcase phone app (DFU).
3. **Eye tracker** found: set `streams.gaze.name`, `channels` to the device's channel labels, `x_channel` to the
   horizontal gaze channel, `valid_channel` (or `""` if there is none; then NaN means invalid), `coords: normalized`
   if values are 0..1, and `screen.width_px` to the participant monitor's width. Start with `-NoMockGaze`.
   **Gazepoint**: nothing to edit; start with `-Gazepoint` (see section 2). Set Gazepoint Control to the participant
   monitor, and `screen.width_px` to that monitor's width (1920 for the DELL P2722H).
4. A device with no LSL output: record in its own software for the whole session with system timestamps. Every
   marker has `unix_time`, so the device PC and this PC must be the same machine or time-synced. No taps or F9 are
   needed for the PPG band: `analysis\merge_session.py` corrects its clock (section 4b). F9 still logs an optional
   `sync_key` marker.
5. Dry run with a teammate as `PILOT1`, then check the session folder: the ECG CSV shows clear beats,
   `features.csv` has `hr_value` filled in, gaze x moves between the two panes.

The mock sensors never start a second stream of a type that is already on the network, so starting without the
switches while a real device is streaming is safe; the dashboard badge says SIMULATED or LIVE DEVICE per stream.
A missing stream never stops a session: its signal is shown as NO STREAM and its value stays empty.

## 4b. Run sheet with PPG + Gazepoint (FIX2, 24 Nov 2026)

1. **Gazepoint Control**: position the participant (distance indicator in the middle, about 60-65 cm), calibrate.
   Do **not** run the Gazepoint Analysis screen recording during sessions unless a 5-minute test with it keeps the
   bridge at about 60 Hz: on 20 Nov the laptop slowed the tracker to 23-35 Hz. Laptop on the charger, best
   performance mode, other apps closed.
2. **PPG app**: band on (placement from the PPG test below), Driver A PA = 20 mA, pulse wave visible, then **Start**.
3. `powershell -ExecutionPolicy Bypass -File scripts\start.ps1 -Gazepoint -NoMockECG`. The dashboard Gaze card
   shows the rate (about 60 Hz) and the on-screen share, and turns red if either drops.
4. Enter the participant ID. **Do not skip the 1-minute rest**: it is the sensors' baseline. (Ctrl+Shift+Right
   needs a second press within 3 s during rest; DEV ids skip at once.)
5. During the session, use the **manual trigger** (see below). After "session ended": **Stop** the PPG recording.
   No taps, no F9.
6. Merge and check:
   ```powershell
   conda run -n gripsense python analysis\merge_session.py --session data\sessions\<folder> --ppg <ppg_folder>
   ```
   Optional: `--gazepoint-yml <gazepoint_project>\user\0000-user.yml.gz` if Analysis recorded.
   It writes `merged_windows.csv` (one row per 2 s: phase, episode, heart rate, gaze, pupil, typing, mouse),
   `sync_report.json` and `sync_check.png` into the session folder and prints a short summary. Check: PPG method
   `motion_fit` (or `stop_time`), no warning, gaze minutes below 55 Hz = 0.

**Manual trigger (FIX2-E1).** Press **Ctrl+Shift+Y** (on any keyboard plugged into this laptop while the participant
page has focus; a second USB keyboard for the researcher works best), or the dashboard's **Force trigger** button.
Nothing changes on the participant's screen. It counts only from the **2nd wrong answer** of the current failure, like
the sensors; an earlier press is ignored and the dashboard says "Trigger ignored: too early", so press again after the
2nd wrong answer. The dashboard never shows which failures are repair ones, so press by one rule every time: only
after the 2nd wrong answer on the current bug, and only when frustration is clearly visible (sigh, swearing, leaning
back / hands off the keyboard, hard typing, "this is useless"). Markers: `force_trigger_pressed` (with `via`),
`force_trigger_ignored` (with `reason`), and `trigger_point` with `source: manual` when it counts.

**How the clocks line up.** Testbed, gaze bridge and Gazepoint Analysis (`TIMETICK`) all use the laptop's LSL clock.
The PPG app stamps samples with laptop time from the moment Start is pressed, but the band starts sending about 3.6 s
later; the file's own stop time gives that delay, and arm movement vs typing checks it per quarter of the session
(20 Nov: 3.63 to 3.79 s, i.e. about 0.15 s drift in 20 min).

**PPG placement (decided 24 Nov):** on the wrist of the non-dominant hand, back of the wrist like a watch, about 2
finger-widths above the wrist bone, snug; participants type normally with both hands. P01: heart rate usable in 50%
of windows (20 Nov, upper arm: 29%). Typing with one hand made participants look at the keyboard
(72% of gaze below the screen while typing on 20 Nov).

**Assistant behaviour since FIX4** (details in `REVIEW_FIXES_4.md`): a failure always ends with the **correct code
for that test** (the whole corrected method, scripted, with an Apply button; it also wipes earlier wrong edits in that
method). Repair failures: as soon as a trigger counts (from the 2nd wrong reply: complaint words, Ctrl+Shift+Y, sensor
rule), the next reply is the one-line acknowledgement + the code. No-repair failures: 3 wrong replies, then the code
(no acknowledgement). Asking for the solution or about a test during the explanation loop moves on to that test.
Asking again about a test that already got its fix (still failing) sends the same fix again. Check with
`python tools\verify_correct_fixes.py` (must print ALL GOOD).

**Since FIX3** (details in `REVIEW_FIXES_3.md`): up to **3** wrong replies per failure; which
failures are repaired depends on their order in the task (the assignment's F1+F3 pattern = 1st and 3rd failure,
F2+F4 = 2nd and 4th); no scripted wrong fix breaks the whole file any more (`tools\verify_wrong_fixes.py`).
**Since FIX2** (details in `REVIEW_FIXES_2.md`): the wrong
replies are written live by the LLM from the script so they answer what the participant said (scripted text if the
LLM slips); a message about another test parks the current failure until the participant comes back to it; a repair
is one reply (acknowledgement + help). Check the live replies once with your keys:
`conda run -n gripsense python backend\check_fix2_llm.py`.

## 5. Layout

```
backend/   main.py (server, LSL outlets, markers, feature loop)  orchestrator.py (replies, episodes)
           adaptation.py  features.py  recorder.py  llm.py  protocol.py (timing constants)  config.py
           lsl_util.py  mock_sensors.py  check_streams.py  check_llm.py  webcam_recorder.py  tests/
frontend/  src/App.tsx (participant)  src/Dashboard.tsx  src/ws.ts  src/applyCode.ts  public/pyodideWorker.js
scripts/   setup.ps1  start.ps1
analysis/  build_episode_table.py  plot_session.py  train_detector.py  common.py  power.py
```

Run the backend by hand (for debugging): `cd backend; python main.py`, mock sensors:
`python mock_sensors.py`, frontend: `cd frontend; npm run dev`.
