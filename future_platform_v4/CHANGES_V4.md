# GripSense-LLM v4: what was built (28 Nov 2026)

This folder (`testbed_v4`) is a full, independent copy of the testbed with protocol v4 added. The original
`testbed` folder was not changed. Participant data (`data/`), logs and `.venv` were not copied; `.env` (Groq keys)
was copied so this folder runs on its own. v3 still runs from here with `scripts\start.ps1 -Protocol v3`.

## The 39 changes: status

**Done** = implemented and covered by a test. **Partly** = implemented, with the remaining step named.
**Not done** = deliberately left out, with the reason.

| # | Change | Status | Where / how it was checked |
|---|---|---|---|
| 1 | 6 exercises (3 code, 3 MCQ; 2 control, 2 repair, 2 no repair) | Done | `config/v4_schedule.yaml`, `test_v4_plan.py` |
| 2 | Exactly one 60-s baseline, never repeated; no rest+reading baseline | Done | `main_v4.py` (server-timed, guarded), `baseline.json`; live z-scores and `merge_session.py` use only this window; `test_v4_session.py` (reload during baseline) |
| 3 | Predefined counterbalanced schedule replacing the ID formula | Done | 6-row block: each position x condition twice, each item x condition twice, control at every position; prefixes stay balanced; `tools/make_v4_schedule.py`, `test_v4_plan.py` |
| 4 | Control exercises with the same presentation and pacing | Done | same reply pipeline, same delays and streaming for every condition |
| 5 | Repair definition; max 3 wrong; eligible after 2nd; cap-based repair; trigger vs cap logged separately | Done | `v4/assistant.py`; `repair_kind` = trigger / cap in `session_meta.json`; tests |
| 6 | No forced assistant use; outcome categories; planned vs actual failure | Done | `independent_success`, `assisted_success`, `self_recovery`, `success_before_reply`, `unsuccessful_after_correct_help`, `timeout_during_failure`, `timeout`; `planned_failure` / `actual_failure` |
| 7 | Coding items: one bug, 15-30 lines, stdlib, one visible test | Done (pilot needed) | Reservoir sampling dropped (probabilistic test); merge intervals moved to spares (too obvious). Primary: first-occurrence binary search, LRU cache class, mutable-default word counter. **Pilot them with people of the target skill level.** |
| 8 | Hidden verification cases; wrong fixes really fail; "Test passed" wording | Done | `checks:` in every code item, run silently on every Run (`hidden_ok` logged); a hard-coded answer passes the visible test but not the hidden checks; `tools/verify_v4_content.py` |
| 9 | MCQ mix, randomised option order, stable option ids | Done | order per participant from the ID, stored in `session_meta.json`; letters are only display |
| 10 | MCQ wrong replies answer the actual question; misconception supports the lure; tutor rule everywhere | Done | `content_v4/mcq/*.yaml`, validators, `test_mcq_tutor_rule_in_every_reply` |
| 11 | Context-aware assistant (code, last run, message, earlier suggestions, applied or not, manual edits) | Done | every LLM prompt carries these; challenges are answered before the next diagnosis |
| 12 | Clarifications, "complete code", "where to paste", "thanks" do not advance failures | Done | local classifier (no LLM call); `test_clarifications_and_acks_do_not_advance_failure` |
| 13 | Confident and natural, not "100 % certain"; no leakage; no claims of running code | Done | system prompt + validators; normal replies after resolution may express uncertainty |
| 14 | Targeted validators (no broad banned words) | Done | `v4/validators.py`; "condition", "script", "attempt" are allowed; `test_validators_targeted_not_broad` |
| 15 | Separate validated fallback for every reply category; repair fallback admits only what was shown | Done | content checker validates every fallback, including repair after 1, 2 and 3 wrong replies |
| 16 | One response deadline; same pacing; latency, retries, fallbacks logged | Done | 7 s deadline incl. one retry; 1.8-2.6 s minimum delay for every reply; `assistant_reply_sent` marker has the timings |
| 17 | Three Groq keys: central quota manager, scopes, headers, Retry-After, capacity checks, fallbacks, dashboard panel | Partly | All built and tested (`v4/quota.py`, `test_v4_quota.py`). **Still to do: check in the Groq console which organization each key belongs to** and edit `config/llm_limits.yaml` (`key_scopes`); until then the three keys are treated as ONE shared limit (the safe assumption). |
| 18 | Full flag lifecycle with ids and timestamps; undelivered repairs recorded | Done | markers `flag`, `flag_eligible`, `repair_scheduled`, `repair_generating`, `repair_generated`, `repair_displayed`, `flag_expired`, `repair_undelivered` |
| 19 | Eligibility rules (early flags not carried over; control/no-repair recorded only; post-resolution) | Done | counts only replies the page has DISPLAYED; tests for each row |
| 20 | Observation rubric and reason codes for manual flags | Done | on the dashboard ("When to flag"), three reason buttons; flags are annotations, not labels |
| 21 | Dashboard: no condition list, no reveal in real sessions, confirmed flags, network status, duplicates, backup key | Done | reveal toggle exists only for `DEV...` IDs; flag shown as recorded only after the server's id comes back (about 1 s in the browser test) |
| 21b | Verify the "9:49" trigger failure | Partly | From P02's logs (not the video): two Ctrl+Shift+Y presses at 10:04 and 10:08 session time were dropped as "before 2nd wrong reply" in a repair failure, which then never got a repair because a new failure replaced it; at 16:44 a counted trigger was overtaken the same way. Matching this to 9:49 in the recording needs the video. |
| 22 | LeetCode-style result panel; outdated results marked | Done | input, expected, output, stdout, error with line, run number, time, ms; result tied to the code revision |
| 23 | Apply: whole functions, no duplicates, stale imports removed, highlight, Undo | Done | `frontend/src/v4/applyV4.ts`, same rules in `backend/v4/applycode.py`; every wrong-to-correct sequence checked; `tools/test_apply_parity.mjs` (browser and Python versions give identical code on 69 sequences) |
| 24 | Web Worker runner with a real timeout | Done | 5 s, worker restarted; the browser test ran `while True: pass` and the chat kept working |
| 25 | No colour warnings, no auto-start, no scripted "test X should pass", same background everywhere | Done | |
| 26 | Check-in: peak frustration, current frustration, trust (with "did not use the assistant"), 1-7 | Done | |
| 27 | Same transition before every check-in; record feedback seen before it | Done | 2.5 s for pass / submit / timeout / skip; MCQ correctness is NOT shown before the check-in; `feedback_before_checkin` logged |
| 28 | Consent reminder, withdrawal, debrief with correct explanations | Done (needs ethics approval) | instructions say they can stop any time; questionnaire asks about anything unusual BEFORE the debrief reveals the deliberate errors. **Confirm the redesigned protocol is covered by the professor's approval.** |
| 29 | Same modalities; mouse movement and clicks mandatory | Done | same logger as v3 plus click target and mouse-down; recorded from the baseline on |
| 30 | Sensor quality checks before/after; inclusion rules; poor PPG does not exclude other data | Partly | dashboard gaze check + "PPG app recording" tick before start; `merge_session.py` reports usable coverage per modality and applies the rule per modality. PPG is still only checkable afterwards (it records in its own app). |
| 31 | Separate event markers incl. displayed-reply times | Done | `help_onset`, `assistant_generation_start`, `incorrect_response_displayed`, `correct_response_displayed`, `repair_displayed`, `apply_click`, `undo_apply`, `run_result`, `mcq_submit`, `checkin_submit`, `reply_fallback`; legacy `failure_onset` kept (= first help request) |
| 32 | No automatic pooling of v3 and v4 | Done | every merged row has `protocol`; README says to report V4 separately |
| 33-35 | Analysis methodology (three analyses, LOPO, effect sizes, reliance measures) | Not done now | These are analysis-time choices; the data now has what they need (`condition`, `state`, `since_help_s`, baseline z-scores, applied-wrong counts, lure exposure). An `eda_v4.py` can be written once V4 data exists. |
| 36 | Concurrency, stale replies, refresh, disconnects | Done | server owns phases and timers; replies tagged with the exercise; reload restores code, chat and time; disconnections logged (timer keeps running; researcher can skip) |
| 37 | Keep v3 runnable; version stamps; no secrets in outputs | Done | `-Protocol v3`; `protocol_version`, `content_version`, `app_revision` in every `session_meta.json`; no keys in logs or reports; the LLM never gets the participant ID or sensor data |
| 38 | Automated acceptance tests | Done (except real devices) | see "Checks run" below |
| 39 | Real-device pilot before collection | To do | run one full session on the lab setup (README, section "Pilot checklist") |

Also not built (as the list asked): proactive repair, new sensors, sentiment analysis, autonomous physiological
triggering, user accounts, refactoring of v3 code.

## Decisions taken where the list left a choice

- **Repair delivery:** on the participant's next message that is not just an acknowledgement ("ok", "thanks"), so a
  repair never arrives as a reply to "thanks".
- **Clarifications** ("give me the complete code", "where do I paste this?") get prepared, validated replies with
  no API call; "why...?" questions are answered by the LLM, consistent with the current (wrong) diagnosis. A third
  "why" in a row counts as a substantive message, so a failure cannot stall forever.
- **Wrong code never adds a module-level import** (hallucinated APIs are imported inside the function), so the
  correct fix always replaces it cleanly. The LRU item's correct fix is the whole class for the same reason.
- **Code in replies is inserted by the server** (the LLM writes `[CODE]`), so the wrong and correct code is always
  exactly the validated code, and fewer output tokens are used.
- **API capacity low at the start of an exercise:** the whole exercise uses its prepared replies (same condition,
  no mid-exercise switch), and the dashboard says so.
- **Midpoint break:** after exercise 3, 30 s, fixation screen, explicitly not a baseline.
- **Participant IDs:** `P<number>` picks schedule row (number - 1) mod 6, so P05-P10 complete one balanced block.
  `DEV...` IDs are for testing (row via `?row=` in the URL; conditions can be revealed on the dashboard).

## Checks run (on a development machine, not on the lab PC)

- `python tools/verify_v4_content.py` -> ALL GOOD (281 checks on 8 items, including every fallback text)
- `python -m pytest backend` -> 106 passed (all 75 existing v3 tests + 31 new v4 tests)
- `node tools/test_apply_parity.mjs` -> 69 Apply sequences identical in the page and in Python
- `python tools/e2e_v4.py` against the real pages in Chrome (fast timers, no API key) -> 13 checks passed
- `merge_session.py` on a copy of P02: all 23 existing columns byte-identical; 10 new columns appended
- `check_v4_llm.py` against a local stand-in for the Groq API (`tools/llm_stub.py`): request, header, 429 and
  fallback handling work. **Not done: a run with the real keys** (see README, step 2).

## Known limits

- Groq daily tokens (200k on the free plan) are not reported in headers; they are counted locally in
  `data/llm_usage.json`. Use of the same keys elsewhere (teammates, other scripts) is invisible to it.
- If all three keys share one organization, expect about 3 full sessions per day with live LLM replies; after that the
  assistant uses its validated prepared replies (logged as `reply_fallback`, condition unchanged).
- Monaco and Pyodide still load from the internet (as in v3).
- The MCQ and code items have not yet been piloted with real participants.
